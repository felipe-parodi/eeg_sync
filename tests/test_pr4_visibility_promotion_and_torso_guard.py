"""Pure-CPU tests for PR 4: visibility promotion, shared DA3 depth cache, torso guard, and refresh compatibility.

Runs entirely on CPU with zero torch/transformers/safetensors imports at module
level (and verifies runtime execution with those modules blocked in sys.modules).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import SessionBlock as GazeSessionBlock
from gaze_analysis.depth_metric import (
    build_arg_parser as depth_metric_arg_parser,
)
from gaze_analysis.depth_metric import (
    build_depth_cache_for_frames,
    load_depth_cache,
)
from gaze_analysis.synchrony import (
    SYNC_CONF_MIN,
    _body_energy,
    _torso_centroid,
    compute_movement_sync,
    compute_torso_proximity,
)
from portal import refresh, run_log
from portal.jobs import (
    PortalJobConfig,
    SessionBlock,
    build_phase2_steps,
    describe_step,
)
from video_analysis.gaze_metrics import compute_per_block_gaze_metrics
from video_analysis.pose_metrics import (
    METRICS_VERSION,
    VIS_DIAGNOSTIC_COLUMNS,
    compute_per_block_metrics,
)
from video_inference.visibility import (
    VISIBILITY_VERSION,
)
from video_inference.visibility import (
    build_arg_parser as visibility_arg_parser,
)
from video_inference.visibility import main as visibility_cli_main

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _upright_torso_df(
    n_frames: int,
    *,
    track_id: int = 1,
    cx: float = 300.0,
    sho_y: float = 200.0,
    hip_y: float = 280.0,
    fps: float = 5.0,
    conf: float = 0.90,
    with_vis_cols: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    coords = [
        ("kp_005", cx - 15.0, sho_y),
        ("kp_006", cx + 15.0, sho_y),
        ("kp_011", cx - 12.0, hip_y),
        ("kp_012", cx + 12.0, hip_y),
    ]
    for fidx in range(n_frames):
        ts = fidx / fps
        for kp, x, y in coords:
            row: dict[str, object] = {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": track_id,
                "track_label": "child" if track_id == 1 else "parent",
                "keypoint_name": kp,
                "x_m": x,
                "y_m": y,
                "z_m": 0.0,
                "keypoint_confidence": conf,
            }
            if with_vis_cols:
                row["visibility_score"] = conf
                row["vis_state"] = "visible" if conf >= 0.30 else "occluded"
                row["raw_keypoint_confidence"] = conf
                row["interpolated"] = False
            rows.append(row)
    return pd.DataFrame(rows)


def _populate_cv26_models(repo_root: Path) -> Path:
    models = repo_root / "models"
    (models / "yolo26l-pose.pt").parent.mkdir(parents=True, exist_ok=True)
    (models / "yolo26l-pose.pt").write_bytes(b"pt")
    (models / "hf_models" / "awiros-person-head").mkdir(parents=True, exist_ok=True)
    (models / "hf_models" / "siglip2-base-patch16-naflex").mkdir(
        parents=True, exist_ok=True
    )
    (models / "hf_models" / "sam2.1-hiera-large").mkdir(parents=True, exist_ok=True)
    (models / "hf_models" / "vitpose-plus-large").mkdir(parents=True, exist_ok=True)
    (models / "hf_models" / "DA3METRIC-LARGE").mkdir(parents=True, exist_ok=True)
    return models


def _make_job_config(
    tmp_path: Path,
    *,
    include_gaze: bool = True,
    with_cache: bool = True,
    frame_size: tuple[int, int] | None = (960, 540),
) -> PortalJobConfig:
    job_id = "20261219_020000_P401_test"
    output_root = tmp_path / "output"
    job_dir = output_root / "portal_jobs" / job_id
    cfg = PortalJobConfig(
        job_id=job_id,
        session_id="P401",
        video_a=tmp_path / "camera_a.mp4",
        video_b=None,
        job_dir=job_dir,
        output_root=output_root,
        session_config_path=job_dir / "session_config.json",
        blocks=[SessionBlock(name="grocery", start_s=0.0, end_s=60.0, color="green")],
        include_gaze=include_gaze,
        parallel_cameras=False,
        frame_sizes_by_camera=(
            {"camera_a": [frame_size[0], frame_size[1]]} if frame_size else {}
        ),
    )
    if with_cache:
        cache = cfg.session_output_dir / "camera_a" / "intermediate" / "detections.npz"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(b"npz")
    return cfg


# ---------------------------------------------------------------------------
# 1. _torso_centroid adaptive_offset & backward-compatible fallbacks
# ---------------------------------------------------------------------------


def test_torso_centroid_adaptive_offset_zero_jump_on_hip_dropout() -> None:
    """Dropping hips from conf=0.90 to conf=0.05 produces 0 px centroid jump (vs 40 px naive)."""
    df = _upright_torso_df(
        20, track_id=1, cx=300.0, sho_y=200.0, hip_y=280.0, conf=0.90
    )
    # Frames 10..14: both hips drop to conf=0.05 and wander wildly (+150 px).
    both_hips_drop = (df["frame_idx"].between(10, 14)) & (
        df["keypoint_name"].isin(["kp_011", "kp_012"])
    )
    df.loc[both_hips_drop, "keypoint_confidence"] = 0.05
    df.loc[both_hips_drop, "y_m"] = 430.0

    # Frames 15..19: only one hip drops to conf=0.05.
    one_hip_drop = (df["frame_idx"].between(15, 19)) & (df["keypoint_name"] == "kp_011")
    df.loc[one_hip_drop, "keypoint_confidence"] = 0.05
    df.loc[one_hip_drop, "y_m"] = 450.0

    centroids = _torso_centroid(df, track_id=1)
    assert len(centroids) == 20
    # True 4-joint centroid is (300, 240); naive shoulder-only dropout would jump 40 px to y=200!
    np.testing.assert_allclose(centroids["cx"].to_numpy(), 300.0, atol=1e-9)
    np.testing.assert_allclose(centroids["cy"].to_numpy(), 240.0, atol=1e-9)
    max_step = float(np.max(np.abs(np.diff(centroids["cy"].to_numpy()))))
    assert max_step == pytest.approx(0.0, abs=1e-9)

    # Also verify public compute_torso_proximity shows 0 px jump against a stationary parent.
    parent_df = _upright_torso_df(
        20, track_id=0, cx=100.0, sho_y=200.0, hip_y=280.0, conf=0.90
    )
    prox = compute_torso_proximity(
        pd.concat([parent_df, df], ignore_index=True),
        parent_track_id=0,
        child_track_id=1,
    )
    assert len(prox) == 20
    np.testing.assert_allclose(prox["torso_distance_px"].to_numpy(), 200.0, atol=1e-9)


def test_torso_centroid_adaptive_offset_shoulders_drop_and_vis_score_precedence() -> (
    None
):
    """Handles shoulder dropout symmetrically and prefers visibility_score over raw confidence."""
    df = _upright_torso_df(
        16,
        track_id=1,
        cx=400.0,
        sho_y=180.0,
        hip_y=260.0,
        conf=0.90,
        with_vis_cols=True,
    )
    # Frames 8..11: shoulders occluded (visibility_score=0.05, stale keypoint_confidence=0.90!).
    sho_occ = (df["frame_idx"].between(8, 11)) & (
        df["keypoint_name"].isin(["kp_005", "kp_006"])
    )
    df.loc[sho_occ, "visibility_score"] = 0.05
    df.loc[sho_occ, "vis_state"] = "occluded"
    df.loc[sho_occ, "y_m"] = 50.0  # wild glitch on occluded shoulders

    # Frames 12..15: hips occluded via visibility_score while stale keypoint_confidence stays 0.90.
    hip_occ = (df["frame_idx"].between(12, 15)) & (
        df["keypoint_name"].isin(["kp_011", "kp_012"])
    )
    df.loc[hip_occ, "visibility_score"] = 0.05
    df.loc[hip_occ, "vis_state"] = "occluded"
    df.loc[hip_occ, "y_m"] = 500.0

    centroids = _torso_centroid(df, track_id=1)
    assert len(centroids) == 16
    np.testing.assert_allclose(centroids["cx"].to_numpy(), 400.0, atol=1e-9)
    np.testing.assert_allclose(centroids["cy"].to_numpy(), 220.0, atol=1e-9)


def test_torso_centroid_fallbacks_few_frames_no_hips_no_conf_and_bridged_inferred() -> (
    None
):
    """Covers <5 strong frames fallback, 0-hip fallback, no-confidence synthetic df, and inferred bridge."""
    # 1. Fewer than 5 strong frames: only 3 frames at conf=0.40 (>= 0.30 fallback still works!)
    df_few = _upright_torso_df(
        6, track_id=1, cx=200.0, sho_y=100.0, hip_y=180.0, conf=0.40
    )
    df_few.loc[
        (df_few["frame_idx"] >= 3) & df_few["keypoint_name"].isin(["kp_011", "kp_012"]),
        "keypoint_confidence",
    ] = 0.05
    c_few = _torso_centroid(df_few, track_id=1)
    assert len(c_few) == 6
    np.testing.assert_allclose(c_few["cy"].to_numpy(), 140.0, atol=1e-9)

    # 2. Zero 4-joint frames (hips occluded everywhere): falls back cleanly to available shoulders.
    df_nohip = _upright_torso_df(
        6, track_id=1, cx=200.0, sho_y=100.0, hip_y=180.0, conf=0.90
    )
    df_nohip.loc[
        df_nohip["keypoint_name"].isin(["kp_011", "kp_012"]), "keypoint_confidence"
    ] = 0.05
    c_nohip = _torso_centroid(df_nohip, track_id=1)
    assert len(c_nohip) == 6
    np.testing.assert_allclose(c_nohip["cy"].to_numpy(), 100.0, atol=1e-9)

    # 3. Synthetic DataFrame with NO keypoint_confidence or visibility_score column.
    df_noconf = _upright_torso_df(
        4, track_id=0, cx=150.0, sho_y=120.0, hip_y=200.0
    ).drop(columns=["keypoint_confidence"])
    c_noconf = _torso_centroid(df_noconf, track_id=0)
    assert len(c_noconf) == 4
    np.testing.assert_allclose(c_noconf["cx"].to_numpy(), 150.0, atol=1e-9)
    np.testing.assert_allclose(c_noconf["cy"].to_numpy(), 160.0, atol=1e-9)

    # 4. Bridged 'inferred' row (score=0.0, interpolated=True) keeps continuity,
    #    while fully occluded torso frame is omitted.
    df_br = _upright_torso_df(
        10,
        track_id=1,
        cx=250.0,
        sho_y=150.0,
        hip_y=230.0,
        conf=0.90,
        with_vis_cols=True,
    )
    # Frame 6: shoulders validly bridged, hips occluded -> stays at cy=190 via adaptive_offset!
    f6_sho = (df_br["frame_idx"] == 6) & df_br["keypoint_name"].isin(
        ["kp_005", "kp_006"]
    )
    df_br.loc[f6_sho, ["keypoint_confidence", "visibility_score"]] = 0.0
    df_br.loc[f6_sho, "interpolated"] = True
    df_br.loc[f6_sho, "vis_state"] = "inferred"
    f6_hip = (df_br["frame_idx"] == 6) & df_br["keypoint_name"].isin(
        ["kp_011", "kp_012"]
    )
    df_br.loc[f6_hip, ["keypoint_confidence", "visibility_score"]] = 0.0
    df_br.loc[f6_hip, "vis_state"] = "occluded"
    df_br.loc[f6_hip, "y_m"] = 999.0
    # Frame 8: all 4 torso joints occluded -> omitted cleanly.
    f8 = df_br["frame_idx"] == 8
    df_br.loc[f8, ["keypoint_confidence", "visibility_score"]] = 0.05
    df_br.loc[f8, "vis_state"] = "occluded"
    c_br = _torso_centroid(df_br, track_id=1)
    assert 6 in set(c_br["frame_idx"])
    assert 8 not in set(c_br["frame_idx"])
    assert float(c_br.loc[c_br["frame_idx"] == 6, "cy"].iloc[0]) == pytest.approx(190.0)


# ---------------------------------------------------------------------------
# 2. _body_energy & compute_movement_sync: visible legs, occluded legs, inferred bridge
# ---------------------------------------------------------------------------


def _make_full_17kp_sync_df(
    n_frames: int,
    parent_leg_dx: np.ndarray,
    child_leg_dx: np.ndarray,
    *,
    parent_upper_dx: np.ndarray | None = None,
    child_upper_dx: np.ndarray | None = None,
    leg_vis: float = 0.90,
    leg_raw_conf: float = 0.90,
    leg_state: str = "visible",
    fps: float = 5.0,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if parent_upper_dx is None:
        parent_upper_dx = np.zeros(n_frames, dtype=float)
    if child_upper_dx is None:
        child_upper_dx = np.zeros(n_frames, dtype=float)
    for i in range(n_frames):
        ts = round(i / fps, 6)
        for tid, u_dx, l_dx in (
            (0, parent_upper_dx[i], parent_leg_dx[i]),
            (1, child_upper_dx[i], child_leg_dx[i]),
        ):
            for k in range(17):
                is_leg = k >= 13
                dx = l_dx if is_leg else u_dx
                vis = leg_vis if is_leg else 0.90
                raw_c = leg_raw_conf if is_leg else 0.90
                st = leg_state if is_leg else "visible"
                rows.append(
                    {
                        "frame_idx": i,
                        "timestamp_s": ts,
                        "track_id": tid,
                        "track_label": "parent" if tid == 0 else "child",
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": 100.0 * tid + 5.0 * k + float(dx),
                        "y_m": 200.0 + 4.0 * k,
                        "z_m": 0.0,
                        "keypoint_confidence": raw_c,
                        "visibility_score": vis,
                        "vis_state": st,
                        "raw_keypoint_confidence": raw_c,
                        "interpolated": False,
                    }
                )
    return pd.DataFrame(rows)


def test_body_energy_preserves_visible_legs_and_excludes_calibrated_occluded_legs() -> (
    None
):
    """Visible legs retain locomotion sync; calibrated occluded legs drop out cleanly."""
    rng = np.random.default_rng(42)
    n_frames = 250  # 50 s at 5 fps -> multiple 20 s windows
    leg_walk = np.cumsum(rng.normal(0.0, 5.0, n_frames))

    # 1. Only legs move synchronously (upper body still), legs visible -> strong sync!
    vis_leg_df = _make_full_17kp_sync_df(
        n_frames,
        leg_walk,
        leg_walk,
        leg_vis=0.85,
        leg_raw_conf=0.85,
        leg_state="visible",
    )
    real_vis, _ = compute_movement_sync(vis_leg_df, 0, 1)
    assert not real_vis.empty
    assert real_vis["sync_r"].mean() > 0.90

    # 2. Upper body moves synchronously; legs are calibrated occluded (vis=0.05, raw conf=0.90!)
    #    with wild 500 px noise on child legs -> exact invariance to occluded leg noise!
    upper_walk = np.cumsum(rng.normal(0.0, 4.0, n_frames))
    clean_occ = _make_full_17kp_sync_df(
        n_frames,
        np.zeros(n_frames),
        np.zeros(n_frames),
        parent_upper_dx=upper_walk,
        child_upper_dx=upper_walk,
        leg_vis=0.05,
        leg_raw_conf=0.90,
        leg_state="occluded",
    )
    noisy_occ = _make_full_17kp_sync_df(
        n_frames,
        rng.normal(0.0, 500.0, n_frames),
        rng.normal(0.0, 500.0, n_frames),
        parent_upper_dx=upper_walk,
        child_upper_dx=upper_walk,
        leg_vis=0.05,
        leg_raw_conf=0.90,
        leg_state="occluded",
    )
    r_clean, _ = compute_movement_sync(clean_occ, 0, 1)
    r_noisy, _ = compute_movement_sync(noisy_occ, 0, 1)
    assert not r_clean.empty
    np.testing.assert_allclose(r_clean["sync_r"], r_noisy["sync_r"], atol=1e-9)


def test_body_energy_guards_inferred_bridge_and_blanks_occluded_and_long_runs() -> None:
    """Valid <= 1 s interior 'inferred' bridges avoid 3-frame blanking; occluded/long/edge blank."""
    # Single keypoint moving at constant 100 px/s (20 px per 0.2 s frame) over 12 frames.
    t = np.round(np.arange(12, dtype=float) * 0.2, 6)
    x = (100.0 + 100.0 * t)[:, None]
    y = np.full((12, 1), 200.0, dtype=float)
    conf = np.full((12, 1), 0.90, dtype=float)
    interp = np.zeros((12, 1), dtype=bool)
    state = np.full((12, 1), "visible", dtype=object)

    # Case A: 1-frame valid interior inferred bridge at idx=5 (conf=0.0, interpolated=True, vis_state='inferred').
    conf_br = conf.copy()
    interp_br = interp.copy()
    state_br = state.copy()
    conf_br[5, 0] = 0.0
    interp_br[5, 0] = True
    state_br[5, 0] = "inferred"

    e_br = _body_energy(
        x, y, conf_br, t, SYNC_CONF_MIN, interpolated=interp_br, vis_state=state_br
    )
    # Zero 3-frame blanking: frames 4, 5, 6 all retain exact 100.0 px/s velocity!
    np.testing.assert_allclose(e_br, 100.0, atol=1e-6)

    # Contrast with Case B: interpolated=True + vis_state='occluded' with 10,000 px glitch at idx=5!
    # Must STILL blank frames 4, 5, 6 (exact 0 leak of the 10,000 px outlier!).
    x_occ = x.copy()
    x_occ[5, 0] = 10_000.0
    state_occ = state.copy()
    state_occ[5, 0] = "occluded"
    e_occ = _body_energy(
        x_occ,
        y,
        conf_br,
        t,
        SYNC_CONF_MIN,
        interpolated=interp_br,
        vis_state=state_occ,
    )
    # Every frame equals clean 100.0 px/s (frames 4, 5, 6 blanked and filled by run mean 100.0,
    # NEVER inflated by the 10,000 px occluded outlier!).
    np.testing.assert_allclose(e_occ, 100.0, atol=1e-6)

    # Case C: Long > 1 s inferred run (6 frames = 1.2 s at 5 fps, indices 3..8) is NOT bridged.
    x_long = x.copy()
    x_long[3:9, 0] = 5_000.0
    conf_long = conf.copy()
    interp_long = interp.copy()
    state_long = state.copy()
    conf_long[3:9, 0] = 0.0
    interp_long[3:9, 0] = True
    state_long[3:9, 0] = "inferred"
    e_long = _body_energy(
        x_long,
        y,
        conf_long,
        t,
        SYNC_CONF_MIN,
        interpolated=interp_long,
        vis_state=state_long,
    )
    np.testing.assert_allclose(e_long, 100.0, atol=1e-6)

    # Case D: Boundary edge-hold inferred row (idx=0) is NOT flanked by two valid endpoints -> blanked.
    x_edge = x.copy()
    x_edge[0, 0] = 5_000.0
    conf_edge = conf.copy()
    interp_edge = interp.copy()
    state_edge = state.copy()
    conf_edge[0, 0] = 0.0
    interp_edge[0, 0] = True
    state_edge[0, 0] = "inferred"
    e_edge = _body_energy(
        x_edge,
        y,
        conf_edge,
        t,
        SYNC_CONF_MIN,
        interpolated=interp_edge,
        vis_state=state_edge,
    )
    np.testing.assert_allclose(e_edge, 100.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Portal build_phase2_steps: visibility promotion + shared DA3 depth cache
# ---------------------------------------------------------------------------


def test_portal_phase2_wires_visibility_and_shared_da3_depth_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CV26+DA3 builds depth_cache.npz once and shares it with visibility and gaze_metrics."""
    monkeypatch.delenv("PORTAL_CV26_ENABLED", raising=False)
    repo_root = tmp_path / "repo_full"
    _populate_cv26_models(repo_root)
    cfg = _make_job_config(
        tmp_path, include_gaze=True, with_cache=True, frame_size=(960, 540)
    )

    steps = build_phase2_steps(cfg, repo_root=repo_root)
    names = [s.name for s in steps]
    by_name = {s.name: s for s in steps}

    assert (
        names.index("filter tracks camera_a")
        < names.index("refine keypoints camera_a")
        < names.index("close contact camera_a")
        < names.index("depth cache camera_a")
        < names.index("score visibility camera_a")
        < names.index("interpolate tracks camera_a")
        < names.index("smooth tracks camera_a")
        < names.index("pose metrics camera_a")
        < names.index("gaze metrics camera_a")
    )

    depth_step = by_name["depth cache camera_a"]
    assert depth_step.gpu_heavy is True
    assert depth_step.optional is False
    assert "gaze_analysis.depth_metric" in depth_step.argv
    assert depth_step.argv[depth_step.argv.index("--output") + 1].endswith(
        str(Path("intermediate") / "depth_cache.npz")
    )
    assert "--depth-model" in depth_step.argv

    vis_step = by_name["score visibility camera_a"]
    assert vis_step.gpu_heavy is False
    assert vis_step.optional is False
    assert "video_inference.visibility" in vis_step.argv
    assert vis_step.argv[vis_step.argv.index("--pose-input") + 1] == "pose_3d_rts.csv"
    assert (
        vis_step.argv[vis_step.argv.index("--tracks-input") + 1]
        == "tracks_2d_filtered.csv"
    )
    assert vis_step.argv[vis_step.argv.index("--output") + 1] == "pose_3d_vis.csv"
    assert (
        vis_step.argv[vis_step.argv.index("--visibility-cues") + 1]
        == "intermediate/visibility_cues.npz"
    )
    assert (
        vis_step.argv[vis_step.argv.index("--depth-cache") + 1]
        == "intermediate/depth_cache.npz"
    )
    assert vis_step.argv[vis_step.argv.index("--image-size") + 1] == "960x540"
    assert "--promote-to-confidence" in vis_step.argv

    interp_step = by_name["interpolate tracks camera_a"]
    assert (
        interp_step.argv[interp_step.argv.index("--pose-input") + 1]
        == "pose_3d_vis.csv"
    )

    gaze_step = by_name["gaze metrics camera_a"]
    assert "--depth-gate" in gaze_step.argv
    assert (
        gaze_step.argv[gaze_step.argv.index("--depth-cache") + 1]
        == "intermediate/depth_cache.npz"
    )
    assert gaze_step.gpu_heavy is False

    # Plain-language STEP_STAGE_TABLE entries
    assert describe_step("depth cache camera_a")["stage"] == "track_refine"
    assert describe_step("score visibility camera_a")["stage"] == "track_refine"
    assert describe_step("score visibility camera_a")["message"] != "Working."
    assert describe_step("depth cache camera_a")["message"] != "Working."


def test_portal_phase2_cpu_only_fallback_without_weights_or_cv26(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without DA3/CV26 weights (or PORTAL_CV26_ENABLED=0), visibility still runs pure-CPU Tier 1."""
    monkeypatch.delenv("PORTAL_CV26_ENABLED", raising=False)
    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    cfg = _make_job_config(
        tmp_path, include_gaze=True, with_cache=True, frame_size=(854, 480)
    )

    steps = build_phase2_steps(cfg, repo_root=empty_root)
    by_name = {s.name: s for s in steps}
    assert "depth cache camera_a" not in by_name
    assert "close contact camera_a" not in by_name
    vis_step = by_name["score visibility camera_a"]
    assert (
        vis_step.argv[vis_step.argv.index("--pose-input") + 1] == "pose_3d_refined.csv"
    )
    assert "--depth-cache" not in vis_step.argv
    assert "--promote-to-confidence" in vis_step.argv
    assert vis_step.argv[vis_step.argv.index("--image-size") + 1] == "854x480"
    assert "--depth-gate" not in by_name["gaze metrics camera_a"].argv

    # Even with full weights on disk, PORTAL_CV26_ENABLED=0 disables DA3 depth cache cleanly.
    full_root = tmp_path / "full_repo"
    _populate_cv26_models(full_root)
    monkeypatch.setenv("PORTAL_CV26_ENABLED", "0")
    off_by_name = {s.name: s for s in build_phase2_steps(cfg, repo_root=full_root)}
    assert "depth cache camera_a" not in off_by_name
    assert "--depth-cache" not in off_by_name["score visibility camera_a"].argv


def test_shared_depth_cache_cli_feeds_visibility_cli_and_gaze_metrics_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_depth_cache_for_frames writes compact float16 cache reused by both visibility and gaze_metrics."""
    cv2 = pytest.importorskip("cv2")
    import gaze_analysis.depth_metric as dm

    cam_dir = tmp_path / "camera_a"
    frames_dir = cam_dir / "frames"
    frames_dir.mkdir(parents=True)

    img_w, img_h = 800, 480
    idx_rows = []
    for fidx in range(5):
        name = f"frame_{fidx + 1:06d}.jpg"
        cv2.imwrite(str(frames_dir / name), np.zeros((img_h, img_w, 3), dtype=np.uint8))
        idx_rows.append(
            {"frame_idx": fidx, "timestamp_s": fidx * 0.2, "image_name": name}
        )
    pd.DataFrame(idx_rows).to_csv(frames_dir / "frame_index.csv", index=False)

    # Mock DA3 predictor: x < 600 is 2.0 m, x >= 600 is 3.8 m background wall,
    # and a foreground 1.2 m occluder sits over child knee at (500, 320).
    calls = 0

    def fake_predict(imgs: list[np.ndarray]) -> list[np.ndarray]:
        nonlocal calls
        calls += 1
        out = []
        for _im in imgs:
            dmap = np.full((280, 504), 2.0, dtype=np.float32)
            # x >= 600 / 800 * 504 = 378 -> 3.8 m background
            dmap[:, 378:] = 3.8
            # Foreground occluder around (500/800*504=315, 320/480*280=187)
            dmap[165:210, 290:340] = 1.2
            out.append(dmap)
        return out

    cache_path = cam_dir / "intermediate" / "depth_cache.npz"
    build_depth_cache_for_frames(
        frames_dir, cache_path, batch_size=2, max_width=240, predictor=fake_predict
    )
    assert cache_path.is_file()
    assert (
        calls == 2
    )  # 3 strided keyframes (0, 2, 4) with default stride=2, batch_size=2

    # Check real orig_size preserved while stored maps are compact float16 (144x240)
    compact = load_depth_cache(cache_path, resize_to_orig=False)
    assert set(compact.keys()) == {0, 1, 2, 3, 4}
    assert compact[0].shape == (144, 240)
    full = load_depth_cache(cache_path, resize_to_orig=True)
    assert full[0].shape == (480, 800)

    # Build pose_3d_refined.csv + tracks_2d_filtered.csv and run visibility CLI with --promote-to-confidence
    pose_rows = []
    track_rows = []
    for fidx in range(5):
        ts = fidx * 0.2
        track_rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 1,
                "track_label": "child",
                "bbox_x1": 450.0,
                "bbox_y1": 100.0,
                "bbox_x2": 550.0,
                "bbox_y2": 400.0,
                "track_confidence": 0.95,
            }
        )
        for k in range(17):
            # Put knee kp_013 inside the 1.2 m foreground occluder at (500, 320)
            kx = 500.0 if k == 13 else (490.0 + (k % 3) * 10.0)
            ky = 320.0 if k == 13 else (120.0 + k * 14.0)
            pose_rows.append(
                {
                    "frame_idx": fidx,
                    "timestamp_s": ts,
                    "track_id": 1,
                    "track_label": "child",
                    "keypoint_name": f"kp_{k:03d}",
                    "x_m": kx,
                    "y_m": ky,
                    "z_m": 0.0,
                    "keypoint_confidence": 0.90,
                }
            )
    pd.DataFrame(pose_rows).to_csv(cam_dir / "pose_3d_refined.csv", index=False)
    pd.DataFrame(track_rows).to_csv(cam_dir / "tracks_2d_filtered.csv", index=False)

    # Block DA3 loader so neither visibility nor gaze_metrics can invoke DA3 again!
    def forbid_da3(*_args, **_kwargs):
        raise AssertionError("DA3 must not be loaded when depth_cache.npz is shared")

    monkeypatch.setattr(dm, "load_da3_metric_large", forbid_da3)

    visibility_cli_main(
        [
            "--camera-dir",
            str(cam_dir),
            "--pose-input",
            "pose_3d_refined.csv",
            "--tracks-input",
            "tracks_2d_filtered.csv",
            "--output",
            "pose_3d_vis.csv",
            "--visibility-cues",
            "intermediate/visibility_cues.npz",
            "--depth-cache",
            "intermediate/depth_cache.npz",
            "--image-size",
            "800x480",
            "--promote-to-confidence",
        ]
    )
    vis_df = pd.read_csv(cam_dir / "pose_3d_vis.csv")
    knee_rows = vis_df[vis_df["keypoint_name"] == "kp_013"]
    assert (knee_rows["visibility_score"] < 0.15).all()
    np.testing.assert_allclose(
        knee_rows["keypoint_confidence"].to_numpy(),
        knee_rows["visibility_score"].to_numpy(),
        atol=1e-9,
    )
    np.testing.assert_allclose(
        knee_rows["raw_keypoint_confidence"].to_numpy(), 0.90, atol=1e-9
    )
    assert (knee_rows["vis_state"] == "occluded").all()

    # Reuse the exact same depth_cache.npz in gaze_metrics with DA3 blocked!
    gaze_rows = []
    gaze_tracks = []
    gaze_poses = []
    for fidx in range(5):
        ts = fidx * 0.2
        gaze_rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 0,
                "gaze_peak_x": 680.0 / img_w,  # lands on 3.8 m wall behind child
                "gaze_peak_y": 140.0 / img_h,
                "inout_score": 0.95,
            }
        )
        gaze_rows.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 1,
                "gaze_peak_x": 150.0 / img_w,  # lands on 2.0 m parent face
                "gaze_peak_y": 140.0 / img_h,
                "inout_score": 0.95,
            }
        )
        gaze_tracks.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 0,
                "bbox_x1": 100.0,
                "bbox_y1": 100.0,
                "bbox_x2": 200.0,
                "bbox_y2": 400.0,
            }
        )
        gaze_tracks.append(
            {
                "frame_idx": fidx,
                "timestamp_s": ts,
                "track_id": 1,
                "bbox_x1": 550.0,
                "bbox_y1": 100.0,
                "bbox_x2": 720.0,
                "bbox_y2": 400.0,
            }
        )
        for tid, hx in ((0, 150.0), (1, 580.0)):
            for k in range(5):
                gaze_poses.append(
                    {
                        "frame_idx": fidx,
                        "timestamp_s": ts,
                        "track_id": tid,
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": hx + (k - 2) * 4.0,
                        "y_m": 140.0,
                        "z_m": 0.0,
                        "keypoint_confidence": 0.9,
                    }
                )
    gaze_res = compute_per_block_gaze_metrics(
        pd.DataFrame(gaze_rows),
        pd.DataFrame(gaze_poses),
        pd.DataFrame(gaze_tracks),
        np.array([]),
        [],
        [GazeSessionBlock("grocery", 0.0, 2.0, "#2196F3")],
        image_width=img_w,
        image_height=img_h,
        depth_gate=True,
        delta_z_m=0.20,
        depth_cache_path=cache_path,
    )
    assert not gaze_res["categories_df"].empty
    # Parent gaze on 3.8 m wall behind 2.0 m child is demoted -> child_watching only!
    assert (gaze_res["categories_df"]["gaze_category"] == "child_watching").all()

    # Parser smoke checks for new CLI flags
    dm_args = depth_metric_arg_parser().parse_args(
        ["--camera-dir", str(cam_dir), "--device", "cpu"]
    )
    assert dm_args.camera_dir == cam_dir
    v_args = visibility_arg_parser().parse_args(
        [
            "--camera-dir",
            str(cam_dir),
            "--output",
            "pose_3d_vis.csv",
            "--visibility-cues",
            "intermediate/visibility_cues.npz",
            "--image-size",
            "960x540",
            "--promote-to-confidence",
        ]
    )
    assert v_args.pose_output == "pose_3d_vis.csv"
    assert v_args.vitpose_cues == "intermediate/visibility_cues.npz"
    assert v_args.image_size == "960x540"
    assert v_args.promote_to_confidence is True


# ---------------------------------------------------------------------------
# 4. Version stamps & backward-compatible portal/refresh.py on legacy 9-col CSV
# ---------------------------------------------------------------------------


def test_metrics_and_visibility_version_stamps_and_run_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """METRICS_VERSION is 2026-12-19 and visibility_version is stamped accurately."""
    assert METRICS_VERSION == "2026-12-19"
    assert VISIBILITY_VERSION == "1.0.0"

    pose_df = pd.concat(
        [
            _upright_torso_df(
                10, track_id=0, cx=200.0, sho_y=120.0, hip_y=200.0, with_vis_cols=True
            ),
            _upright_torso_df(
                10, track_id=1, cx=400.0, sho_y=160.0, hip_y=220.0, with_vis_cols=True
            ),
        ],
        ignore_index=True,
    )
    blocks = [
        GazeSessionBlock("grocery", 0.0, 2.0, "#2196F3"),
        GazeSessionBlock("empty_later", 50.0, 60.0, "#999"),
    ]
    res = compute_per_block_metrics(pose_df, blocks, frame_rate=5.0)
    for stats in res["block_stats"]:
        assert stats["metrics_version"] == "2026-12-19"
        assert stats["visibility_version"] == "1.0.0"

    cfg = _make_job_config(tmp_path, include_gaze=False, with_cache=False)
    cfg.job_dir.mkdir(parents=True, exist_ok=True)
    cfg.session_output_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run_log, "_git_commit", lambda: "deadbee")
    monkeypatch.setattr(run_log, "_gpu_names", lambda: [])
    rec = run_log.write_run_record(cfg, "complete")
    assert rec["code"]["metrics_version"] == "2026-12-19"
    assert rec["code"]["visibility_version"] == "1.0.0"
    saved = json.loads((cfg.session_output_dir / "run_info.json").read_text("utf-8"))
    assert saved["code"]["visibility_version"] == "1.0.0"


def test_portal_refresh_succeeds_end_to_end_on_legacy_9col_pose_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """portal/refresh.py cleanly refreshes an older job whose pose_3d_smooth.csv has only 9 columns."""
    job_root = tmp_path / "portal_jobs"
    output_root = tmp_path / "output"
    session_id = "1018_legacy"
    job_dir = job_root / "20261201_120000_1018_legacy_abc"
    cam_dir = output_root / session_id / "camera_a"
    job_dir.mkdir(parents=True)
    cam_dir.mkdir(parents=True)

    (job_dir / "status.json").write_text(
        json.dumps({"state": "complete"}), encoding="utf-8"
    )
    (job_dir / "job_config.json").write_text(
        json.dumps({"session_id": session_id}), encoding="utf-8"
    )
    (job_dir / "metrics_version.txt").write_text("2026-12-17\n", encoding="utf-8")
    (job_dir / "job.log").write_text("", encoding="utf-8")
    (job_dir / "session_config.json").write_text(
        json.dumps(
            {
                "session_id": session_id,
                "output_dir": str(output_root / session_id),
                "image_width": 854,
                "image_height": 480,
                "frame_rate": 5.0,
                "camera_mappings": [
                    {"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 1}
                ],
                "session_blocks": [
                    {
                        "name": "grocery",
                        "start_s": 0.0,
                        "end_s": 30.0,
                        "color": "#2196F3",
                    }
                ],
                "session_blocks_by_camera": {
                    "camera_a": [
                        {
                            "name": "grocery",
                            "start_s": 0.0,
                            "end_s": 30.0,
                            "color": "#2196F3",
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    # Write a strict legacy 9-column pose_3d_smooth.csv (NO visibility_score/vis_state/raw_keypoint_confidence/interpolated)
    rng = np.random.default_rng(7)
    n_fr = 150  # 30 s at 5 fps
    walk = np.cumsum(rng.normal(0.0, 3.0, n_fr))
    legacy_rows: list[dict[str, object]] = []
    for fidx in range(n_fr):
        ts = round(fidx * 0.2, 6)
        for tid, base_x, sho_y, hip_y in (
            (0, 220.0, 120.0, 200.0),
            (1, 460.0, 160.0, 220.0),
        ):
            for k in range(17):
                if k in (5, 6):
                    ky = sho_y
                elif k in (11, 12):
                    ky = hip_y
                else:
                    ky = sho_y + 10.0 * k
                legacy_rows.append(
                    {
                        "frame_idx": fidx,
                        "timestamp_s": ts,
                        "track_id": tid,
                        "track_label": "parent" if tid == 0 else "child",
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": base_x + walk[fidx] + (k - 8) * 2.0,
                        "y_m": ky,
                        "z_m": 0.0,
                        "keypoint_confidence": 0.05 if (tid == 1 and k >= 13) else 0.90,
                    }
                )
    legacy_df = pd.DataFrame(legacy_rows)
    assert list(legacy_df.columns) == [
        "frame_idx",
        "timestamp_s",
        "track_id",
        "track_label",
        "keypoint_name",
        "x_m",
        "y_m",
        "z_m",
        "keypoint_confidence",
    ]
    legacy_df.to_csv(cam_dir / "pose_3d_smooth.csv", index=False)

    assert refresh.needs_refresh(job_dir, output_root) is True

    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(repo_root / "src"))
    refresh.refresh_job(job_dir, output_root, repo_root=repo_root)

    assert refresh.needs_refresh(job_dir, output_root) is False
    assert (job_dir / refresh.MARKER_NAME).read_text(encoding="utf-8").strip() == (
        "2026-12-19"
    )
    summary = json.loads(
        (cam_dir / "pose_metrics_summary.json").read_text(encoding="utf-8")
    )
    assert len(summary) == 1
    row = summary[0]
    assert row["metrics_version"] == "2026-12-19"
    assert row["visibility_version"] == "raw_confidence"
    assert row["proximity_median"] > 100.0
    assert "sync_mean" in row
    for col in VIS_DIAGNOSTIC_COLUMNS:
        assert col in row
    assert (output_root / session_id / "session_metrics.csv").is_file()
    assert (output_root / session_id / "task_metrics.csv").is_file()
    assert (output_root / session_id / "report.html").is_file()
    assert (job_dir / f"{session_id}_results.zip").is_file()


# ---------------------------------------------------------------------------
# 5. Pure-CPU isolation with torch / transformers / safetensors blocked
# ---------------------------------------------------------------------------


def test_pr4_modules_run_with_torch_transformers_safetensors_blocked(
    tmp_path: Path,
) -> None:
    """Confirm all PR 4 modules import and execute cleanly with ML stacks blocked."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "for mod in ('torch', 'transformers', 'safetensors'):\n"
        "    sys.modules[mod] = None\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from gaze_analysis import depth_metric, synchrony\n"
        "from portal import jobs, refresh, run_log\n"
        "from video_analysis import pose_metrics\n"
        "from video_inference import visibility\n"
        "assert pose_metrics.METRICS_VERSION == '2026-12-19'\n"
        "assert visibility.VISIBILITY_VERSION == '1.0.0'\n"
        "rows = []\n"
        "for f in range(8):\n"
        "    for kp, y in (('kp_005', 200.0), ('kp_006', 200.0), ('kp_011', 280.0), ('kp_012', 280.0)):\n"
        "        rows.append({'frame_idx': f, 'timestamp_s': f * 0.2, 'track_id': 1, 'keypoint_name': kp,\n"
        "                     'x_m': 300.0, 'y_m': 450.0 if (f >= 6 and kp in ('kp_011', 'kp_012')) else y,\n"
        "                     'keypoint_confidence': 0.05 if (f >= 6 and kp in ('kp_011', 'kp_012')) else 0.9})\n"
        "c = synchrony._torso_centroid(pd.DataFrame(rows), 1)\n"
        "assert np.allclose(c['cy'].to_numpy(), 240.0)\n"
        f"root = Path({str(tmp_path)!r})\n"
        "cfg = jobs.PortalJobConfig(\n"
        "    job_id='j', session_id='S', video_a=root / 'a.mp4', video_b=None,\n"
        "    job_dir=root / 'job', output_root=root / 'out',\n"
        "    session_config_path=root / 'job' / 'session_config.json',\n"
        "    blocks=[jobs.SessionBlock('grocery', 0.0, 60.0)], include_gaze=False,\n"
        ")\n"
        "steps = jobs.build_phase2_steps(cfg, repo_root=root)\n"
        "assert any(s.name == 'score visibility camera_a' for s in steps)\n"
        "print('OK')\n"
    )
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**dict(os.environ), "PYTHONPATH": repo_src},
    )
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 6. Exp J Calibration Fixes: Local Torso Offset, Sharp-Limb Depth, Wrist Vel
# ---------------------------------------------------------------------------


def test_torso_centroid_local_adaptive_offset_avoids_upright_to_crouch_jump() -> None:
    """Hip dropout during a crouch must use the local crouched offset, not upright global median."""
    rows = []
    # Frames 0..19: upright standing (shoulder y=100, hip y=200 -> offset=100 px)
    for f in range(20):
        ts = f * 0.2
        for kp, x, y in (
            ("kp_005", 290.0, 100.0),
            ("kp_006", 310.0, 100.0),
            ("kp_011", 290.0, 200.0),
            ("kp_012", 310.0, 200.0),
        ):
            rows.append(
                {
                    "frame_idx": f,
                    "timestamp_s": ts,
                    "track_id": 1,
                    "keypoint_name": kp,
                    "x_m": x,
                    "y_m": y,
                    "keypoint_confidence": 0.90,
                }
            )
    # Frames 20..25: crouched/leaning (shoulder y=200, hip y=230 -> local offset=30 px, cy=215)
    # Frame 22 & 23: hips drop out to conf=0.05 (occluded behind shelf)
    for f in range(20, 26):
        ts = f * 0.2
        drop = f in (22, 23)
        for kp, x, y, c in (
            ("kp_005", 290.0, 200.0, 0.90),
            ("kp_006", 310.0, 200.0, 0.90),
            ("kp_011", 290.0, 420.0 if drop else 230.0, 0.05 if drop else 0.90),
            ("kp_012", 310.0, 420.0 if drop else 230.0, 0.05 if drop else 0.90),
        ):
            rows.append(
                {
                    "frame_idx": f,
                    "timestamp_s": ts,
                    "track_id": 1,
                    "keypoint_name": kp,
                    "x_m": x,
                    "y_m": y,
                    "keypoint_confidence": c,
                }
            )
    c_df = _torso_centroid(pd.DataFrame(rows), track_id=1)
    crouch_cy = c_df[c_df["frame_idx"].isin([21, 22, 23, 24])]["cy"].to_numpy()
    # Global median offset=100 would have jumped cy from 215 -> 250 (+35 px)!
    # Local adaptive offset keeps cy smoothly at 215.0 px (0 px jump!).
    np.testing.assert_allclose(crouch_cy, 215.0, atol=1e-6)


def test_depth_weight_preserves_sharp_seated_profile_limbs_while_crushing_fuzzy_occluders() -> (
    None
):
    """Seated side-profile limbs at dz=-0.45 m stay visible if ViTPose heatmap is sharp."""
    from video_inference.visibility import compute_depth_weight

    z_vec = np.full((1, 17), 2.80, dtype=np.float64)
    z_vec[0, 13] = 2.35  # dz = -0.45 m (forward-extending seated knee)
    z_vec[0, 14] = 2.35  # dz = -0.45 m (occluded behind foreground beanbag)
    z_vec[0, 9] = 2.40  # dz = -0.40 m (reaching arm forward)
    conf = np.full((1, 17), 0.90, dtype=np.float64)
    w_hm = np.full((1, 17), 0.88, dtype=np.float64)
    vp = np.full((1, 17), 0.85, dtype=np.float64)
    # Right knee (14) has diffuse occluded heatmap
    w_hm[0, 14] = 0.45
    vp[0, 14] = 0.50

    w_d = compute_depth_weight(z_vec, conf=conf, heatmap_weight=w_hm, vit_peak=vp)
    assert w_d[0, 13] == pytest.approx(1.0)
    assert w_d[0, 9] == pytest.approx(1.0)
    assert w_d[0, 14] < 0.25  # fuzzy occluded knee still strongly crushed


def test_wrist_velocity_gate_allows_fast_reaching_motion_with_full_arm_norm() -> None:
    """Fast toddler wrist motion (page turning/reaching) is not clipped by tiny forearm prior."""
    from video_inference.visibility import compute_kinematic_gate

    n = 12
    ts = np.arange(n, dtype=np.float64) * 0.2
    xy = np.zeros((n, 17, 2), dtype=np.float64)
    conf = np.full((n, 17), 0.90, dtype=np.float64)
    boxes = np.tile(np.array([250.0, 100.0, 350.0, 300.0]), (n, 1))
    # Stable torso + small toddler arm (uarm=25 px, farm=18 px -> full arm=43 px)
    for t in range(n):
        xy[t, 0] = [300.0, 120.0]
        xy[t, 5] = [285.0, 150.0]
        xy[t, 6] = [315.0, 150.0]
        xy[t, 7] = [280.0, 175.0]
        xy[t, 8] = [320.0, 175.0]
        xy[t, 9] = [275.0, 193.0]
        xy[t, 10] = [325.0, 193.0]
        xy[t, 11] = [290.0, 210.0]
        xy[t, 12] = [310.0, 210.0]
        xy[t, 13] = [290.0, 250.0]
        xy[t, 14] = [310.0, 250.0]
        xy[t, 15] = [290.0, 290.0]
        xy[t, 16] = [310.0, 290.0]
    # Rapid 20 px 1-frame reach on left wrist (kp_009) at t=6:
    # > 0.75 * 18 px (old forearm norm would clip!) but < 0.75 * 43 px (full arm norm keeps!)
    xy[6, 9] = [257.0, 185.0]
    g_kin, diag = compute_kinematic_gate(xy, conf, ts, boxes, is_child=True)
    assert diag["g_vel"][6, 9] == pytest.approx(1.0)
    assert g_kin[6, 9] >= 0.85

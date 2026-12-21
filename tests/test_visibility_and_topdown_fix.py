"""Pure-CPU tests for PR 2: topdown_refine fixes, multi-cue visibility, shared depth cache, and report diagnostics.

Runs entirely on CPU with zero torch/transformers/safetensors imports at module
level (and verifies runtime execution with those modules blocked in sys.modules).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import SessionBlock
from gaze_analysis.depth_metric import (
    extract_keypoint_depth_cues,
    load_depth_cache,
    save_depth_cache,
)
from video_analysis.gaze_metrics import (
    build_arg_parser as gaze_metrics_arg_parser,
)
from video_analysis.gaze_metrics import (
    compute_per_block_gaze_metrics,
)
from video_analysis.pose_metrics import (
    METRICS_VERSION,
    VIS_DIAGNOSTIC_COLUMNS,
    compute_per_block_metrics,
    quality_verdict,
)
from video_analysis.session_report import (
    build_all_sessions_table,
    build_all_sessions_task_table,
    collect_session_rows,
    collect_task_rows,
    render_report_html,
    write_session_outputs,
)
from video_inference.detection_cache import DetCache, attach_yolo26_sigma_hook
from video_inference.topdown_refine import (
    decode_heatmaps,
    fuse_person_keypoints,
    load_visibility_cues,
    refine_pose_csv,
)
from video_inference.visibility import (
    compute_bbox_containment_weight,
    compute_depth_weight,
    compute_frame_edge_weight,
    compute_heatmap_uncertainty_weight,
    compute_kinematic_gate,
    compute_mask_weight,
    score_pose_visibility,
)
from video_inference.visibility import (
    main as visibility_cli_main,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _upright_skeleton(
    cx: float = 300.0,
    top_y: float = 100.0,
    scale: float = 1.0,
    conf: float = 0.90,
) -> np.ndarray:
    """Clean anatomically consistent COCO-17 skeleton in pixels."""
    k = np.zeros((17, 3), dtype=np.float64)
    # Head (0..4)
    k[0] = [cx, top_y + 18 * scale, conf]
    k[1] = [cx - 6 * scale, top_y + 12 * scale, conf]
    k[2] = [cx + 6 * scale, top_y + 12 * scale, conf]
    k[3] = [cx - 12 * scale, top_y + 16 * scale, conf]
    k[4] = [cx + 12 * scale, top_y + 16 * scale, conf]
    # Shoulders, elbows, wrists (5..10)
    k[5] = [cx - 24 * scale, top_y + 42 * scale, conf]
    k[6] = [cx + 24 * scale, top_y + 42 * scale, conf]
    k[7] = [cx - 30 * scale, top_y + 82 * scale, conf]
    k[8] = [cx + 30 * scale, top_y + 82 * scale, conf]
    k[9] = [cx - 32 * scale, top_y + 116 * scale, conf]
    k[10] = [cx + 32 * scale, top_y + 116 * scale, conf]
    # Hips, knees, ankles (11..16)
    k[11] = [cx - 16 * scale, top_y + 106 * scale, conf]
    k[12] = [cx + 16 * scale, top_y + 106 * scale, conf]
    k[13] = [cx - 18 * scale, top_y + 162 * scale, conf]
    k[14] = [cx + 18 * scale, top_y + 162 * scale, conf]
    k[15] = [cx - 18 * scale, top_y + 220 * scale, conf]
    k[16] = [cx + 18 * scale, top_y + 220 * scale, conf]
    return k


def _make_pose_and_tracks_from_seq(
    seq_by_track: dict[int, list[np.ndarray]],
    boxes_by_track: dict[int, list[tuple[float, float, float, float]]],
    *,
    fps: float = 5.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pose_rows = []
    track_rows = []
    for tid, k_seq in seq_by_track.items():
        label = "parent" if tid == 0 else "child"
        b_seq = boxes_by_track[tid]
        for fidx, (kps, box) in enumerate(zip(k_seq, b_seq)):
            ts = fidx / fps
            track_rows.append(
                {
                    "frame_idx": fidx,
                    "timestamp_s": ts,
                    "track_id": tid,
                    "track_label": label,
                    "bbox_x1": box[0],
                    "bbox_y1": box[1],
                    "bbox_x2": box[2],
                    "bbox_y2": box[3],
                    "track_confidence": 0.95,
                }
            )
            for k in range(17):
                pose_rows.append(
                    {
                        "frame_idx": fidx,
                        "timestamp_s": ts,
                        "track_id": tid,
                        "track_label": label,
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": float(kps[k, 0]),
                        "y_m": float(kps[k, 1]),
                        "z_m": 0.0,
                        "keypoint_confidence": float(kps[k, 2]),
                    }
                )
    return pd.DataFrame(pose_rows), pd.DataFrame(track_rows)


# ---------------------------------------------------------------------------
# 1. topdown_refine: Heatmap uncertainty, OOB kill, bbox margin, blending, L-R swap
# ---------------------------------------------------------------------------


def test_decode_heatmaps_stats_and_uncertainty_ramps() -> None:
    """decode_heatmaps extracts sharp vs bimodal vs flat vs border stats cleanly."""
    h, w = 64, 48
    yy, xx = np.mgrid[0:h, 0:w]
    heat = np.zeros((1, 17, h, w), dtype=np.float32)

    # Joint 0: clean sharp unimodal Gaussian near center (sigma=2.0, peak=0.95)
    heat[0, 0] = 0.95 * np.exp(-((yy - 32.0) ** 2 + (xx - 24.0) ** 2) / (2 * 2.0**2))
    # Joint 1: bimodal heatmap (two equal peaks far apart -> high second_peak_ratio)
    heat[0, 1] = 0.85 * np.exp(
        -((yy - 20.0) ** 2 + (xx - 16.0) ** 2) / (2 * 2.0**2)
    ) + 0.70 * np.exp(-((yy - 44.0) ** 2 + (xx - 34.0) ** 2) / (2 * 2.0**2))
    # Joint 2: diffuse / flat noise heatmap (low curvature, low mass_5x5, high entropy)
    heat[0, 2] = 0.20 + 0.02 * np.exp(
        -((yy - 32.0) ** 2 + (xx - 24.0) ** 2) / (2 * 10.0**2)
    )
    # Joint 3: peak pinned to bottom heatmap border (hm_border_dist == 0)
    heat[0, 3] = 0.90 * np.exp(-((yy - 63.0) ** 2 + (xx - 24.0) ** 2) / (2 * 2.0**2))
    for k in range(4, 17):
        heat[0, k] = heat[0, 0]

    boxes = np.array([[100.0, 50.0, 260.0, 350.0]], dtype=np.float32)

    # Default return_stats=False remains backward-compatible single array
    kps_only = decode_heatmaps(heat, boxes)
    assert isinstance(kps_only, np.ndarray)
    assert kps_only.shape == (1, 17, 3)

    kps, stats = decode_heatmaps(heat, boxes, return_stats=True)
    np.testing.assert_allclose(kps, kps_only)
    for key in (
        "vit_peak",
        "hess_curv",
        "mass_5x5",
        "second_peak_ratio",
        "entropy_relu",
        "hm_border_dist",
    ):
        assert key in stats
        assert stats[key].shape == (1, 17)
        assert np.all(np.isfinite(stats[key]))

    # Sharp unimodal joint 0 beats bimodal (1), diffuse (2), and border (3)
    assert stats["hess_curv"][0, 0] > 0.17
    assert stats["second_peak_ratio"][0, 0] < 0.05
    assert stats["mass_5x5"][0, 0] > 0.50
    assert stats["hm_border_dist"][0, 0] >= 20

    assert stats["second_peak_ratio"][0, 1] > 0.75
    assert stats["hess_curv"][0, 2] < 0.05
    assert stats["mass_5x5"][0, 2] < 0.05
    assert stats["entropy_relu"][0, 2] > 0.95
    assert stats["hm_border_dist"][0, 3] == 0.0

    w_hm = compute_heatmap_uncertainty_weight(
        hess_curv=stats["hess_curv"],
        second_peak_ratio=stats["second_peak_ratio"],
        mass_5x5=stats["mass_5x5"],
        hm_border_dist=stats["hm_border_dist"],
    )
    assert w_hm[0, 0] > 0.90
    assert w_hm[0, 1] < 0.75
    assert w_hm[0, 2] < 0.35
    assert w_hm[0, 3] <= 0.50


def test_fuse_person_keypoints_fixes_smuggling_oob_margin_blending_and_lr_swap() -> (
    None
):
    """Verify every PR 2 fix in fuse_person_keypoints while keeping student conf unchanged."""
    box = np.array([250.0, 90.0, 350.0, 330.0])  # bw=100, bh=240 -> scale=240
    # Lower margin = 0.04*240 = 9.6 px; upper margin = 0.15*240 = 36 px; jump limit = 0.35*240 = 84 px
    student = _upright_skeleton(cx=300.0, top_y=100.0, scale=1.0, conf=0.90)
    refined = student.copy()
    refined[:, :2] += 4.0

    # 1. Hard image-bounds OOB check: joint 16 lands at y=545 >= H=540 -> rejected
    refined[16, :2] = [318.0, 545.0]
    # 2. Tightened lower-body bbox margin (0.04 -> 9.6 px) vs upper-body (0.15 -> 36 px):
    #    - ankle 15 at y=346 (16 px below y2=330 -> outside 9.6 px, inside 36 px) -> REJECTED
    #    - wrist 10 at x=370 (20 px outside x2=350 -> inside 36 px) -> ACCEPTED
    refined[15, :2] = [282.0, 346.0]
    refined[10, :2] = [370.0, 216.0]
    # 3. Stop OKS smuggling occluded lower limb: student knee 13 conf=0.10, refined weak (0.45)
    student[13, 2] = 0.10
    refined[13, 2] = 0.45
    refined[13, :2] = [286.0, 266.0]
    # 4. Strong calibrated vit_vis >= 0.65 strictly inside box rescues low-conf student knee 14
    student[14, 2] = 0.10
    refined[14, 2] = 0.85
    refined[14, :2] = [322.0, 266.0]
    # 5. Wild ViTPose lower-body jump (> 0.35 * 240 = 84 px) rejected when student confident
    refined[11, :2] = [284.0, 300.0]  # student[11] y=206 -> jump=94 px > 84 px
    # 6. Smooth linear blending near threshold [0.30, 0.45]: joint 7 at score=0.375 -> alpha=0.5
    refined[7, :2] = student[7, :2] + np.array([10.0, 0.0])
    refined[7, 2] = 0.375

    fused, used = fuse_person_keypoints(
        student,
        refined,
        box_height=240.0,
        box_width=100.0,
        box_xyxy=box,
        image_size=(960, 540),
    )
    assert used is True
    # Confidences always preserved verbatim in PR 2
    np.testing.assert_allclose(fused[:, 2], student[:, 2])
    # OOB image joint 16 rejected
    np.testing.assert_allclose(fused[16, :2], student[16, :2])
    # Lower-body margin rejected ankle 15, upper-body margin accepted wrist 10
    np.testing.assert_allclose(fused[15, :2], student[15, :2])
    np.testing.assert_allclose(fused[10, :2], refined[10, :2])
    # Weak occluded lower limb 13 not smuggled
    np.testing.assert_allclose(fused[13, :2], student[13, :2])
    # Strong in-box lower limb 14 accepted
    np.testing.assert_allclose(fused[14, :2], refined[14, :2])
    # Wild lower-body jump 11 rejected
    np.testing.assert_allclose(fused[11, :2], student[11, :2])
    # Smooth linear blend at 0.375 -> exact midpoint (+5.0 px)
    np.testing.assert_allclose(fused[7, :2], student[7, :2] + np.array([5.0, 0.0]))

    # 7. L<->R ankle swap guard: ViTPose swaps L/R ankles on same person -> un-swapped cleanly!
    stu_lr = _upright_skeleton(cx=300.0, top_y=100.0, scale=1.0, conf=0.90)
    ref_lr = stu_lr.copy()
    ref_lr[15, :2] = stu_lr[16, :2] + np.array([1.0, 0.0])
    ref_lr[16, :2] = stu_lr[15, :2] + np.array([-1.0, 0.0])
    fused_lr, used_lr = fuse_person_keypoints(
        stu_lr, ref_lr, box_height=240.0, box_width=100.0, box_xyxy=box
    )
    assert used_lr is True
    # Un-swapped back to the correct anatomical sides!
    np.testing.assert_allclose(fused_lr[15, :2], stu_lr[15, :2] + np.array([-1.0, 0.0]))
    np.testing.assert_allclose(fused_lr[16, :2], stu_lr[16, :2] + np.array([1.0, 0.0]))


def test_refine_pose_csv_persists_visibility_cues_and_keeps_confidence(
    tmp_path: Path,
) -> None:
    """refine_pose_csv writes intermediate/visibility_cues.npz without changing keypoint_confidence."""
    cam_dir = tmp_path / "camera_a"
    cam_dir.mkdir(parents=True)
    k0 = _upright_skeleton(cx=300.0, top_y=100.0, conf=0.88)
    box0 = (250.0, 90.0, 350.0, 330.0)
    pose_df, tracks_df = _make_pose_and_tracks_from_seq({0: [k0]}, {0: [box0]})
    tracks_df.to_csv(cam_dir / "tracks_2d_filtered.csv", index=False)
    pose_df.to_csv(cam_dir / "pose_3d_filtered.csv", index=False)

    def mock_refiner(batch: list) -> list[list[np.ndarray]]:
        out = []
        batch_stats = []
        for _f, boxes in batch:
            people = []
            p_stats = []
            for _b in boxes:
                ref = k0.copy()
                ref[:, 0] += 3.0
                ref[:, 2] = 0.82
                people.append(ref)
                p_stats.append(
                    {
                        "vit_peak": np.full(17, 0.82, dtype=np.float32),
                        "hess_curv": np.full(17, 0.20, dtype=np.float32),
                        "mass_5x5": np.full(17, 0.55, dtype=np.float32),
                        "second_peak_ratio": np.full(17, 0.10, dtype=np.float32),
                        "entropy_relu": np.full(17, 0.30, dtype=np.float32),
                        "hm_border_dist": np.full(17, 15.0, dtype=np.float32),
                    }
                )
            out.append(people)
            batch_stats.append(p_stats)
        mock_refiner.last_batch_stats = batch_stats  # type: ignore[attr-defined]
        mock_refiner.last_image_size = (960, 540)  # type: ignore[attr-defined]
        return out

    summary = refine_pose_csv(cam_dir, refiner=mock_refiner)
    assert summary["persons_refined"] == 1
    cues_path = cam_dir / "intermediate" / "visibility_cues.npz"
    assert cues_path.is_file()
    cues = load_visibility_cues(cues_path)
    for key in (
        "frame_idx",
        "track_id",
        "vit_peak",
        "hess_curv",
        "mass_5x5",
        "second_peak_ratio",
        "hm_border_dist",
        "d_yv",
    ):
        assert key in cues
    np.testing.assert_allclose(cues["d_yv"][0], 3.0, atol=1e-4)

    refined_df = pd.read_csv(cam_dir / "pose_3d_refined.csv")
    np.testing.assert_allclose(
        refined_df["keypoint_confidence"].to_numpy(),
        pose_df["keypoint_confidence"].to_numpy(),
    )


# ---------------------------------------------------------------------------
# 2. YOLO26 RLE sigma optional DetCache roundtrip & hook safety
# ---------------------------------------------------------------------------


def test_det_cache_rle_sigma_roundtrip_and_hook_safety(tmp_path: Path) -> None:
    """DetCache stores optional float16 rle_sigma and hook ignores non-YOLO26 models."""
    base = DetCache(
        frame_idx=np.array([0, 1]),
        timestamp_s=np.array([0.0, 0.2]),
        offsets=np.array([0, 1, 2]),
        boxes=np.array([[10, 10, 50, 90], [12, 10, 52, 90]], np.float32),
        conf=np.array([0.85, 0.90], np.float32),
        keypoints=np.zeros((2, 17, 3), np.float32),
        embeddings=np.ones((2, 8), np.float32) / math.sqrt(8),
        image_size=(960, 540),
    )
    p_none = tmp_path / "no_sigma.npz"
    base.save(p_none)
    assert DetCache.load(p_none).rle_sigma is None

    sigma = np.full((2, 17, 2), 3.5, dtype=np.float16)
    with_sig = DetCache(
        frame_idx=base.frame_idx,
        timestamp_s=base.timestamp_s,
        offsets=base.offsets,
        boxes=base.boxes,
        conf=base.conf,
        keypoints=base.keypoints,
        embeddings=base.embeddings,
        image_size=(960, 540),
        rle_sigma=sigma,
    )
    p_sig = tmp_path / "with_sigma.npz"
    with_sig.save(p_sig)
    loaded = DetCache.load(p_sig)
    assert loaded.rle_sigma is not None
    assert loaded.rle_sigma.dtype == np.float16
    assert loaded.rle_sigma.shape == (2, 17, 2)
    np.testing.assert_allclose(loaded.rle_sigma, 3.5, atol=1e-2)

    # Non-YOLO26 / mock models safely return None
    assert attach_yolo26_sigma_hook(object()) is None
    assert attach_yolo26_sigma_hook(None) is None


# ---------------------------------------------------------------------------
# 3. Multi-cue visibility.py: Frame-edge, BBox, 5-Pillar Kinematic Gate, T1/T2/T3
# ---------------------------------------------------------------------------


def test_frame_edge_oob_kill_and_bbox_containment_without_aspect_penalty() -> None:
    """OOB sets w_edge=0 & out_of_frame; exact edges are symmetric 0.50; w_box avoids aspect penalty."""
    xy = np.array(
        [
            [
                [-1.0, 200.0],  # OOB left (x < 0)
                [960.5, 200.0],  # OOB right (x > W)
                [100.0, 541.0],  # OOB bottom (y > H)
                [6.0, 200.0],  # 6 px inside border -> ramp 0.75
                [50.0, 200.0],  # well inside -> 1.0
                [0.0, 200.0],  # exact left boundary -> symmetric 0.50
                [960.0, 200.0],  # exact right boundary -> symmetric 0.50
            ]
            + [[100.0, 200.0]] * 10
        ],
        dtype=np.float64,
    )
    w_edge, oob = compute_frame_edge_weight(xy, (960, 540))
    assert oob[0, 0] and oob[0, 1] and oob[0, 2]
    assert not oob[0, 3] and not oob[0, 4] and not oob[0, 5] and not oob[0, 6]
    assert w_edge[0, 0] == 0.0 and w_edge[0, 1] == 0.0 and w_edge[0, 2] == 0.0
    assert w_edge[0, 3] == pytest.approx(0.75)
    assert w_edge[0, 4] == pytest.approx(1.0)
    assert w_edge[0, 5] == pytest.approx(0.50)
    assert w_edge[0, 6] == pytest.approx(0.50)

    # Seated wide box (bh/bw = 0.60, very compressed aspect ratio!) with ankles inside
    wide_box = np.array([[100.0, 200.0, 300.0, 320.0]])  # bw=200, bh=120
    kps = _upright_skeleton(cx=200.0, top_y=200.0, scale=0.5)[:, :2][None, ...]
    # Put ankles inside wide_box (y=315 <= 320) -> MUST stay 1.0 (no bh/bw penalty!)
    kps[0, 11:17, 1] = np.clip(kps[0, 11:17, 1], 240.0, 315.0)
    w_in = compute_bbox_containment_weight(kps, wide_box)
    assert np.all(w_in[0, 11:17] == 1.0)

    # Put left ankle 12 px below box bottom (below_frac = 12/120 = 0.10 > 0.08 -> 0.0)
    # Put right knee 12 px outside right edge (out_frac = 12/200 = 0.06 -> intermediate decay)
    # Put left wrist 25 px outside right edge (upper body out_frac = 0.125 <= 0.15 -> stays 1.0)
    # Put right wrist 40 px outside right edge (upper body out_frac = 0.20 > 0.15 -> gentle decay)
    kps[0, 15] = [200.0, 332.0]
    kps[0, 14] = [312.0, 290.0]
    kps[0, 9] = [325.0, 250.0]
    kps[0, 10] = [340.0, 250.0]
    w_out = compute_bbox_containment_weight(kps, wide_box)
    assert w_out[0, 15] == 0.0
    assert 0.40 < w_out[0, 14] < 0.70
    assert w_out[0, 9] == 1.0
    assert 0.70 < w_out[0, 10] < 1.0


def test_toddler_foreshortening_and_running_are_never_penalized() -> None:
    """Seated foreshortened toddler limbs and whole-body running pass kinematic gate cleanly."""
    # 1. Seated toddler: bh shrinks 40% vs standing, thighs foreshortened to 0.18 * L_ref
    n_fr = 12
    seq = []
    boxes = []
    for t in range(n_fr):
        k = _upright_skeleton(cx=300.0, top_y=150.0, scale=0.75, conf=0.90)
        if t >= 6:
            # Seated: knees tuck close to hips (severe foreshortening!), box shrinks vertically
            k[13, :2] = k[11, :2] + np.array([-4.0, 8.0])
            k[14, :2] = k[12, :2] + np.array([4.0, 8.0])
            k[15, :2] = k[13, :2] + np.array([-10.0, 14.0])
            k[16, :2] = k[14, :2] + np.array([10.0, 14.0])
            boxes.append((255.0, 145.0, 345.0, 260.0))  # bh drops from 180 -> 115
        else:
            boxes.append((255.0, 145.0, 345.0, 325.0))
        seq.append(k)
    xy = np.stack([k[:, :2] for k in seq], axis=0)
    conf = np.stack([k[:, 2] for k in seq], axis=0)
    ts = np.arange(n_fr, dtype=np.float64) * 0.2
    g_kin, diag = compute_kinematic_gate(
        xy, conf, ts, np.array(boxes, dtype=np.float64), is_child=True
    )
    # s_ortho stays near 1.0 despite 36% bh drop!
    assert np.all(diag["s_ortho"] > 0.90)
    # Foreshortened seated thighs/shins get ZERO stretch penalty!
    assert np.all(diag["g_stretch"][6:, 13:17] == 1.0)
    assert np.all(g_kin[8:, 13:17] >= 0.85)

    # 2. Whole-body running (+35 px/frame horizontal translation, calm relative leg swing)
    run_seq = []
    run_boxes = []
    for t in range(10):
        cx = 120.0 + 35.0 * t
        k = _upright_skeleton(cx=cx, top_y=120.0, scale=0.80, conf=0.92)
        swing = 5.0 * math.sin(t * 0.8)
        k[15, 0] += swing
        k[16, 0] -= swing
        run_seq.append(k)
        run_boxes.append((cx - 45.0, 115.0, cx + 45.0, 315.0))
    xy_r = np.stack([k[:, :2] for k in run_seq], axis=0)
    cf_r = np.stack([k[:, 2] for k in run_seq], axis=0)
    ts_r = np.arange(10, dtype=np.float64) * 0.2
    _, diag_r = compute_kinematic_gate(
        xy_r, cf_r, ts_r, np.array(run_boxes, dtype=np.float64), is_child=True
    )
    assert np.all(diag_r["g_vel"][:, 13:17] == 1.0)

    # 3. Stationary leg teleport (+110 px ankle jump on frame 5) IS caught by g_vel & g_reach!
    tele_seq = [
        _upright_skeleton(cx=300.0, top_y=120.0, scale=0.80, conf=0.90)
        for _ in range(10)
    ]
    tele_seq[5][15, :2] += np.array([110.0, 120.0])
    tele_boxes = [(255.0, 115.0, 345.0, 315.0)] * 10
    _, diag_t = compute_kinematic_gate(
        np.stack([k[:, :2] for k in tele_seq]),
        np.stack([k[:, 2] for k in tele_seq]),
        ts_r,
        np.array(tele_boxes, dtype=np.float64),
        is_child=True,
    )
    assert diag_t["g_vel"][5, 15] <= 0.15
    assert diag_t["g_reach"][5, 15] <= 0.10


def test_hierarchy_jitter_ball_and_lr_swap_gates() -> None:
    """Verify directed hierarchy, jitter-ball vs standing feet-together, and 1-frame L-R swap."""
    # 1. Directed kinematic hierarchy:
    #    - Borderline orphan ankle (c=0.45) with occluded hip+knee (c=0.05) -> suppressed < 0.20
    #    - High-conf peeking knee (c=0.88) with occluded hip (c=0.05) -> survives >= 0.35
    k_hier = _upright_skeleton(cx=300.0, top_y=100.0, scale=1.0, conf=0.90)
    k_hier[11, 2] = 0.05
    k_hier[13, 2] = 0.05
    k_hier[15, 2] = 0.45
    k_hier[12, 2] = 0.05
    k_hier[14, 2] = 0.88
    seq_h = [k_hier.copy() for _ in range(5)]
    box_h = [(250.0, 90.0, 350.0, 330.0)] * 5
    g_h, _ = compute_kinematic_gate(
        np.stack([k[:, :2] for k in seq_h]),
        np.stack([k[:, 2] for k in seq_h]),
        np.arange(5, dtype=np.float64) * 0.2,
        np.array(box_h, dtype=np.float64),
    )
    assert (0.45 * g_h[2, 15]) < 0.20
    assert (0.88 * g_h[2, 14]) >= 0.35

    # 2. Jitter ball (compact oscillating lower body near bbox bottom) vs clean standing feet-together
    n_fr = 9
    jb_seq = []
    jb_boxes = [(250.0, 90.0, 350.0, 235.0)] * n_fr
    for t in range(n_fr):
        k = _upright_skeleton(cx=300.0, top_y=100.0, scale=1.0, conf=0.90)
        # Collapse knees & ankles right below hips (y=206) near box bottom (235) and oscillate!
        osc = 14.0 if (t % 2 == 0) else -14.0
        k[13, :2] = [295.0 + osc, 222.0]
        k[14, :2] = [305.0 - osc, 224.0]
        k[15, :2] = [296.0 - osc, 228.0]
        k[16, :2] = [304.0 + osc, 230.0]
        k[13:17, 2] = 0.55
        jb_seq.append(k)
    _, diag_jb = compute_kinematic_gate(
        np.stack([k[:, :2] for k in jb_seq]),
        np.stack([k[:, 2] for k in jb_seq]),
        np.arange(n_fr, dtype=np.float64) * 0.2,
        np.array(jb_boxes, dtype=np.float64),
    )
    assert np.all(diag_jb["g_jball"][2:-2, 13:17] <= 0.25)

    # Standing feet-together (compact, NOT oscillating, high conf=0.88) -> NOT penalized!
    still_seq = []
    for _ in range(n_fr):
        k = _upright_skeleton(cx=300.0, top_y=100.0, scale=1.0, conf=0.88)
        k[13, :2] = [297.0, 222.0]
        k[14, :2] = [303.0, 222.0]
        k[15, :2] = [297.0, 230.0]
        k[16, :2] = [303.0, 230.0]
        still_seq.append(k)
    _, diag_still = compute_kinematic_gate(
        np.stack([k[:, :2] for k in still_seq]),
        np.stack([k[:, 2] for k in still_seq]),
        np.arange(n_fr, dtype=np.float64) * 0.2,
        np.array(jb_boxes, dtype=np.float64),
    )
    assert np.all(diag_still["g_jball"][:, 13:17] == 1.0)

    # 3. 1-frame isolated L<->R ankle swap at frame 3: penalizes frame 3, NOT recovery frame 4!
    sw_seq = [
        _upright_skeleton(cx=300.0, top_y=100.0, scale=1.0, conf=0.90) for _ in range(7)
    ]
    for k in sw_seq:
        k[15, 0] = 270.0
        k[16, 0] = 330.0
    sw_seq[3][15, :2], sw_seq[3][16, :2] = (
        sw_seq[3][16, :2].copy(),
        sw_seq[3][15, :2].copy(),
    )
    _, diag_sw = compute_kinematic_gate(
        np.stack([k[:, :2] for k in sw_seq]),
        np.stack([k[:, 2] for k in sw_seq]),
        np.arange(7, dtype=np.float64) * 0.2,
        np.array([(250.0, 90.0, 350.0, 330.0)] * 7, dtype=np.float64),
    )
    assert diag_sw["g_lr"][3, 15] == pytest.approx(0.25)
    assert diag_sw["g_lr"][3, 16] == pytest.approx(0.25)
    assert diag_sw["g_lr"][4, 15] == pytest.approx(1.0)
    assert diag_sw["g_lr"][4, 16] == pytest.approx(1.0)

    # 4. Contralateral duplicate snap: right ankle anchored, left ankle teleports onto right!
    dup_seq = [
        _upright_skeleton(cx=300.0, top_y=100.0, scale=1.0, conf=0.90) for _ in range(5)
    ]
    for k in dup_seq:
        k[15, 0] = 270.0
        k[16, 0] = 330.0
    dup_seq[2][15, :2] = dup_seq[2][16, :2] + np.array([-2.0, 0.0])  # L snaps onto R
    _, diag_dup = compute_kinematic_gate(
        np.stack([k[:, :2] for k in dup_seq]),
        np.stack([k[:, 2] for k in dup_seq]),
        np.arange(5, dtype=np.float64) * 0.2,
        np.array([(250.0, 90.0, 350.0, 330.0)] * 5, dtype=np.float64),
    )
    assert diag_dup["g_lr"][2, 15] <= 0.15  # jumping left ankle suppressed
    assert diag_dup["g_lr"][2, 16] == pytest.approx(1.0)  # anchored right ankle intact!


def test_three_tier_graceful_degradation_and_depth_mask_scoring(tmp_path: Path) -> None:
    """Verify T1-only, T1+T2 (asymmetric depth), T1+T2+T3 (SAM2 masks), and CLI."""
    # Two tracks across 5 frames
    p_seq = [
        _upright_skeleton(cx=220.0, top_y=100.0, scale=1.0, conf=0.90) for _ in range(5)
    ]
    c_seq = [
        _upright_skeleton(cx=540.0, top_y=140.0, scale=0.75, conf=0.90)
        for _ in range(5)
    ]
    # Make child right ankle (16) literally OOB on frame 2
    c_seq[2][16, :2] = [555.0, 548.0]
    p_boxes = [(170.0, 90.0, 270.0, 330.0)] * 5
    c_boxes = [(495.0, 130.0, 585.0, 320.0)] * 5
    pose_df, tracks_df = _make_pose_and_tracks_from_seq(
        {0: p_seq, 1: c_seq}, {0: p_boxes, 1: c_boxes}
    )

    # Tier 1 only (no vitpose, no depth, no masks)
    t1 = score_pose_visibility(pose_df, tracks_df, image_size=(960, 540))
    assert {"visibility_score", "vis_state", "raw_keypoint_confidence"} <= set(
        t1.columns
    )
    assert np.all(np.isfinite(t1["visibility_score"]))
    assert ((t1["visibility_score"] >= 0.0) & (t1["visibility_score"] <= 1.0)).all()
    # keypoint_confidence unchanged when promote_to_confidence=False (PR 2 default)
    np.testing.assert_allclose(
        t1["keypoint_confidence"].to_numpy(), pose_df["keypoint_confidence"].to_numpy()
    )
    oob_row = t1[
        (t1["track_id"] == 1)
        & (t1["frame_idx"] == 2)
        & (t1["keypoint_name"] == "kp_016")
    ].iloc[0]
    assert oob_row["visibility_score"] == 0.0
    assert oob_row["vis_state"] == "out_of_frame"

    # Tier 2: Asymmetric depth occlusion
    # Child head/shoulders at Z=2.0 m:
    # - left knee (13) occluded by foreground beanbag at Z=1.50 m (dz = -0.50 m -> heavy penalty!)
    # - left ankle (15) on floor behind at Z=2.40 m (dz = +0.40 m <= 0.55 m -> NO penalty!)
    # - left hip (11) behind background at Z=2.65 m (dz = +0.65 m > 0.30 m -> penalized!)
    z_vec = np.full(17, 2.0, dtype=np.float64)
    z_vec[13] = 1.50
    z_vec[15] = 2.40
    z_vec[11] = 2.65
    w_d = compute_depth_weight(z_vec[None, :], conf=np.full((1, 17), 0.90))
    assert w_d[0, 13] < 0.15
    assert w_d[0, 15] == pytest.approx(1.0)
    assert w_d[0, 11] < 0.30

    depth_cues = {(f, 1): z_vec for f in range(5)}
    t12 = score_pose_visibility(
        pose_df, tracks_df, image_size=(960, 540), depth_cues=depth_cues
    )
    knee_t12 = t12[
        (t12["track_id"] == 1)
        & (t12["frame_idx"] == 2)
        & (t12["keypoint_name"] == "kp_013")
    ].iloc[0]
    assert knee_t12["visibility_score"] < 0.15
    assert knee_t12["vis_state"] == "occluded"

    # Tier 3: SAM 2.1 post-decode mask factor
    w_m = compute_mask_weight(
        in_other_eroded=np.array([[True, True, False, False]]),
        d_out_self_dil3=np.array([[0.0, 0.0, 0.0, 20.0]]),
        c_vit=np.array([[0.60, 0.85, 0.90, 0.90]]),
    )
    assert w_m[0, 0] == 0.0  # in_other & c_vit < 0.75
    assert w_m[0, 1] == pytest.approx(0.10)  # in_other & c_vit >= 0.75
    assert w_m[0, 2] == pytest.approx(1.0)  # inside M_self_dil3
    assert w_m[0, 3] == pytest.approx(math.exp(-4.0), abs=1e-4)  # 20 px outside

    # Tier 3 end-to-end with raw 2D binary masks + DetCache rle_sigma path + visibility_cues.npz
    m_parent = np.zeros((540, 960), dtype=bool)
    m_parent[90:330, 170:270] = True
    m_child = np.zeros((540, 960), dtype=bool)
    m_child[130:270, 495:585] = (
        True  # child mask stops at y=270 (legs below behind furniture!)
    )
    # Put child left ankle (15) inside parent's mask (partner bleed!) and right knee (14) at y=300 (30 px outside child mask)
    c_seq_m = [k.copy() for k in c_seq]
    c_seq_m[1][15, :2] = [220.0, 200.0]  # inside eroded parent mask
    c_seq_m[1][14, :2] = [550.0, 300.0]  # ~27 px outside dilated child mask
    pose_m, tracks_m = _make_pose_and_tracks_from_seq(
        {0: p_seq, 1: c_seq_m}, {0: p_boxes, 1: c_boxes}
    )
    det_cache_path = tmp_path / "detections.npz"
    DetCache(
        frame_idx=np.arange(5, dtype=np.int32),
        timestamp_s=np.arange(5, dtype=np.float64) * 0.2,
        offsets=np.arange(0, 11, 2, dtype=np.int32),
        boxes=np.array(
            [b for pair in zip(p_boxes, c_boxes) for b in pair], dtype=np.float32
        ),
        conf=np.full(10, 0.9, dtype=np.float32),
        keypoints=np.zeros((10, 17, 3), dtype=np.float32),
        embeddings=np.ones((10, 4), dtype=np.float32) * 0.5,
        image_size=(960, 540),
        rle_sigma=np.full((10, 17, 2), 4.0, dtype=np.float16),
    ).save(det_cache_path)
    t123 = score_pose_visibility(
        pose_m,
        tracks_m,
        image_size=(960, 540),
        rle_sigma=det_cache_path,
        mask_cues={1: {0: m_parent, 1: m_child}},
    )
    bleed_row = t123[
        (t123["track_id"] == 1)
        & (t123["frame_idx"] == 1)
        & (t123["keypoint_name"] == "kp_015")
    ].iloc[0]
    outside_row = t123[
        (t123["track_id"] == 1)
        & (t123["frame_idx"] == 1)
        & (t123["keypoint_name"] == "kp_014")
    ].iloc[0]
    head_row = t123[
        (t123["track_id"] == 1)
        & (t123["frame_idx"] == 1)
        & (t123["keypoint_name"] == "kp_000")
    ].iloc[0]
    assert bleed_row["visibility_score"] <= 0.10
    assert outside_row["visibility_score"] < 0.10
    assert head_row["visibility_score"] > 0.70

    # promote_to_confidence=True updates keypoint_confidence while preserving raw_keypoint_confidence
    promoted = score_pose_visibility(
        pose_df,
        tracks_df,
        image_size=(960, 540),
        depth_cues=depth_cues,
        promote_to_confidence=True,
    )
    row_p = promoted[
        (promoted["track_id"] == 1)
        & (promoted["frame_idx"] == 2)
        & (promoted["keypoint_name"] == "kp_013")
    ].iloc[0]
    assert row_p["raw_keypoint_confidence"] == pytest.approx(0.90)
    assert row_p["keypoint_confidence"] == pytest.approx(row_p["visibility_score"])
    assert row_p["keypoint_confidence"] < 0.15

    # CLI smoke test
    cam_dir = tmp_path / "camera_a"
    cam_dir.mkdir()
    pose_df.to_csv(cam_dir / "pose_3d_refined.csv", index=False)
    tracks_df.to_csv(cam_dir / "tracks_2d_filtered.csv", index=False)
    visibility_cli_main(["--camera-dir", str(cam_dir)])
    out_csv = pd.read_csv(cam_dir / "pose_3d_vis.csv")
    assert len(out_csv) == len(pose_df)
    assert {"visibility_score", "vis_state", "raw_keypoint_confidence"} <= set(
        out_csv.columns
    )


# ---------------------------------------------------------------------------
# 4. Shared DA3 depth cache: depth_metric.py + gaze_metrics.py reuse
# ---------------------------------------------------------------------------


def test_shared_depth_cache_roundtrip_keypoint_sampling_and_gaze_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Depth cache saves compact float16 maps, feeds visibility.py, and avoids second DA3 pass."""
    import gaze_analysis.depth_metric as dm

    # 800x480 depth maps where x >= 665 is a 3.8 m background wall, rest is 2.0 m
    maps_in: dict[int, np.ndarray] = {}
    for f in range(5):
        dmap = np.full((480, 800), 2.0, dtype=np.float32)
        dmap[:, 665:] = 3.8
        maps_in[f] = dmap

    cache_path = tmp_path / "intermediate" / "depth_cache.npz"
    save_depth_cache(cache_path, maps_in, max_width=240)
    assert cache_path.is_file()

    # Compact load (resize_to_orig=False) keeps downsampled shape; full load restores 480x800
    compact = load_depth_cache(cache_path, resize_to_orig=False)
    assert compact[0].shape == (144, 240)
    full = load_depth_cache(cache_path, resize_to_orig=True)
    assert full[0].shape == (480, 800)
    assert float(full[0][200, 150]) == pytest.approx(2.0, abs=0.05)
    assert float(full[0][200, 720]) == pytest.approx(3.8, abs=0.05)

    # Extract per-keypoint depth cues straight from compact cache path
    k_child = _upright_skeleton(cx=650.0, top_y=120.0, scale=0.75, conf=0.90)
    k_child[13, :2] = [720.0, 260.0]  # knee lands on 3.8 m wall
    pose_df, tracks_df = _make_pose_and_tracks_from_seq(
        {1: [k_child for _ in range(5)]},
        {1: [(600.0, 110.0, 730.0, 320.0)] * 5},
    )
    kp_cues = extract_keypoint_depth_cues(cache_path, pose_df)
    assert kp_cues["kp_depth_m"].shape == (5, 17)
    assert kp_cues["kp_depth_m"][0, 0] == pytest.approx(2.0, abs=0.05)
    assert kp_cues["kp_depth_m"][0, 13] == pytest.approx(3.8, abs=0.10)

    # gaze_metrics CLI parser exposes --depth-cache and --save-depth-cache
    args = gaze_metrics_arg_parser().parse_args(
        [
            "--camera-dir",
            "cam",
            "--session-config",
            "cfg.json",
            "--depth-gate",
            "--depth-cache",
            "intermediate/depth_cache.npz",
            "--save-depth-cache",
            "intermediate/depth_cache.npz",
        ]
    )
    assert args.depth_cache == "intermediate/depth_cache.npz"
    assert args.save_depth_cache == "intermediate/depth_cache.npz"

    # Reusing --depth-cache MUST NOT call load_da3_metric_large!
    def _forbid_da3(*_args, **_kwargs):
        raise AssertionError("DA3 should not be loaded when depth_cache_path exists")

    monkeypatch.setattr(dm, "load_da3_metric_large", _forbid_da3)

    gaze_rows = []
    p_rows = []
    t_rows = []
    for f in range(5):
        ts = f * 0.2
        gaze_rows.append(
            {
                "frame_idx": f,
                "timestamp_s": ts,
                "track_id": 0,
                "gaze_peak_x": 675.0 / 800.0,
                "gaze_peak_y": 140.0 / 480.0,
                "inout_score": 0.95,
            }
        )
        gaze_rows.append(
            {
                "frame_idx": f,
                "timestamp_s": ts,
                "track_id": 1,
                "gaze_peak_x": 150.0 / 800.0,
                "gaze_peak_y": 140.0 / 480.0,
                "inout_score": 0.95,
            }
        )
        t_rows.append(
            {
                "frame_idx": f,
                "timestamp_s": ts,
                "track_id": 0,
                "bbox_x1": 100.0,
                "bbox_y1": 100.0,
                "bbox_x2": 200.0,
                "bbox_y2": 400.0,
            }
        )
        t_rows.append(
            {
                "frame_idx": f,
                "timestamp_s": ts,
                "track_id": 1,
                "bbox_x1": 600.0,
                "bbox_y1": 100.0,
                "bbox_x2": 700.0,
                "bbox_y2": 400.0,
            }
        )
        for tid, cx in ((0, 150.0), (1, 650.0)):
            for k, (dx, dy) in enumerate(
                ((0, 0), (-10, -8), (10, -8), (-18, 0), (18, 0))
            ):
                p_rows.append(
                    {
                        "frame_idx": f,
                        "timestamp_s": ts,
                        "track_id": tid,
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": cx + dx,
                        "y_m": 140.0 + dy,
                        "z_m": 0.0,
                        "keypoint_confidence": 0.9,
                    }
                )
    blocks = [SessionBlock("free_play", 0.0, 2.0, "green")]
    res = compute_per_block_gaze_metrics(
        pd.DataFrame(gaze_rows),
        pd.DataFrame(p_rows),
        pd.DataFrame(t_rows),
        np.array([]),
        [],
        blocks,
        image_width=800,
        image_height=480,
        depth_gate=True,
        delta_z_m=0.20,
        depth_cache_path=cache_path,
    )
    assert (res["categories_df"]["gaze_category"] == "child_watching").all()

    # Verify save_depth_cache_path writes cache on first pass when DA3 runs once
    saved_cache = tmp_path / "saved_depth_cache.npz"
    res_save = compute_per_block_gaze_metrics(
        pd.DataFrame(gaze_rows),
        pd.DataFrame(p_rows),
        pd.DataFrame(t_rows),
        np.array([]),
        [],
        blocks,
        image_width=800,
        image_height=480,
        depth_gate=True,
        delta_z_m=0.20,
        depth_maps_by_frame=maps_in,
        save_depth_cache_path=saved_cache,
    )
    assert saved_cache.is_file()
    assert (res_save["categories_df"]["gaze_category"] == "child_watching").all()


# ---------------------------------------------------------------------------
# 5. pose_metrics additive vis diagnostics & session_report calm HTML notes
# ---------------------------------------------------------------------------


def test_pose_metrics_visibility_diagnostics_and_unchanged_verdict() -> None:
    """pose_metrics emits additive vis columns without altering quality_verdict."""
    assert METRICS_VERSION == "2026-12-19"

    n_fr = 40
    p_seq = [_upright_skeleton(cx=250.0, top_y=100.0, conf=0.90) for _ in range(n_fr)]
    c_seq = [
        _upright_skeleton(cx=550.0, top_y=140.0, scale=0.75, conf=0.90)
        for _ in range(n_fr)
    ]
    pose_df, _ = _make_pose_and_tracks_from_seq(
        {0: p_seq, 1: c_seq},
        {0: [(200, 90, 300, 330)] * n_fr, 1: [(500, 130, 600, 320)] * n_fr},
    )
    # Add visibility_score where child lower body is occluded (0.10) while raw conf stays 0.90
    pose_df["visibility_score"] = 0.90
    child_lb = (pose_df["track_id"] == 1) & pose_df["keypoint_name"].isin(
        [f"kp_{k:03d}" for k in range(11, 17)]
    )
    pose_df.loc[child_lb, "visibility_score"] = 0.10

    blocks = [SessionBlock("storybook", 0.0, 8.0, "#FF9800")]
    res = compute_per_block_metrics(pose_df, blocks, frame_rate=5.0)
    stats = res["block_stats"][0]

    for col in VIS_DIAGNOSTIC_COLUMNS:
        assert col in stats
    assert stats["upper_body_vis_parent"] == pytest.approx(1.0)
    assert stats["upper_body_vis_child"] == pytest.approx(1.0)
    assert stats["lower_body_vis_parent"] == pytest.approx(1.0)
    assert stats["lower_body_vis_child"] == pytest.approx(0.0)
    assert stats["hip_vis_child"] == pytest.approx(0.0)
    assert stats["metrics_version"] == METRICS_VERSION

    # quality_verdict does NOT downgrade usable due to lower-body occlusion
    verdict_with_low_lb = quality_verdict(
        {
            "valid_seconds_both": 240.0,
            "coverage_both": 0.90,
            "sync_n_windows": 15,
            "upper_body_vis_parent": 0.96,
            "upper_body_vis_child": 0.95,
            "lower_body_vis_parent": 0.90,
            "lower_body_vis_child": 0.20,
        }
    )
    assert verdict_with_low_lb == ("usable", "")


def test_session_report_calm_notes_no_extra_columns_and_csv_passthrough(
    tmp_path: Path,
) -> None:
    """session_report passes vis columns to CSVs and shows calm inline Data check note without widening HTML table."""
    session = tmp_path / "1099"
    cam = session / "camera_a"
    cam.mkdir(parents=True)
    summary_rows = [
        {
            "block": "storybook_part1",
            "block_start_s": 0.0,
            "block_end_s": 100.0,
            "block_frames": 500,
            "frames_with_both": 450,
            "coverage_both": 0.90,
            "low_coverage": False,
            "valid_seconds_both": 90.0,
            "sync_mean": 0.25,
            "sync_chance_mean": 0.02,
            "sync_n_windows": 6,
            "upper_body_vis_parent": 0.96,
            "upper_body_vis_child": 0.94,
            "lower_body_vis_parent": 0.85,
            "lower_body_vis_child": 0.30,
            "hip_vis_parent": 0.90,
            "hip_vis_child": 0.40,
            "metrics_version": METRICS_VERSION,
        },
        {
            "block": "storybook_part2",
            "block_start_s": 120.0,
            "block_end_s": 220.0,
            "block_frames": 500,
            "frames_with_both": 450,
            "coverage_both": 0.90,
            "low_coverage": False,
            "valid_seconds_both": 90.0,
            "sync_mean": 0.25,
            "sync_chance_mean": 0.02,
            "sync_n_windows": 6,
            "upper_body_vis_parent": 0.98,
            "upper_body_vis_child": 0.96,
            "lower_body_vis_parent": 0.85,
            "lower_body_vis_child": 0.40,
            "hip_vis_parent": 0.90,
            "hip_vis_child": 0.50,
            "metrics_version": METRICS_VERSION,
        },
        {
            "block": "grocery",
            "block_start_s": 300.0,
            "block_end_s": 500.0,
            "block_frames": 1000,
            "frames_with_both": 900,
            "coverage_both": 0.90,
            "low_coverage": False,
            "valid_seconds_both": 180.0,
            "sync_mean": 0.20,
            "sync_chance_mean": 0.01,
            "sync_n_windows": 12,
            "upper_body_vis_parent": 0.60,
            "upper_body_vis_child": 0.95,
            "lower_body_vis_parent": 0.40,
            "lower_body_vis_child": 0.80,
            "hip_vis_parent": 0.55,
            "hip_vis_child": 0.85,
            "metrics_version": METRICS_VERSION,
        },
    ]
    (cam / "pose_metrics_summary.json").write_text(
        json.dumps(summary_rows), encoding="utf-8"
    )
    pd.DataFrame(
        [
            {
                "block": "storybook_part1",
                "sync_r": 0.25,
                "segment_id": 0,
                "window_start_s": 0.0,
                "window_end_s": 20.0,
            }
        ]
        * 6
        + [
            {
                "block": "storybook_part2",
                "sync_r": 0.25,
                "segment_id": 0,
                "window_start_s": 120.0,
                "window_end_s": 140.0,
            }
        ]
        * 6
        + [
            {
                "block": "grocery",
                "sync_r": 0.20,
                "segment_id": 0,
                "window_start_s": 300.0,
                "window_end_s": 320.0,
            }
        ]
        * 12
    ).to_csv(cam / "pose_metrics_sync.csv", index=False)

    write_session_outputs(session)
    sess_df = collect_session_rows(session)
    task_df = collect_task_rows(session).set_index("task")
    for col in VIS_DIAGNOSTIC_COLUMNS:
        assert col in sess_df.columns
        assert col in task_df.columns
    # Equal frame weights -> (0.30 + 0.40) / 2 = 0.35
    assert task_df.loc["storybook", "lower_body_vis_child"] == pytest.approx(0.35)
    assert task_df.loc["storybook", "quality_verdict"] == "usable"

    all_sess = build_all_sessions_table(tmp_path)
    all_tasks = build_all_sessions_task_table(tmp_path)
    for col in VIS_DIAGNOSTIC_COLUMNS:
        assert col in all_sess.columns
        assert col in all_tasks.columns

    html_text = render_report_html(session, sess_df, task_df.reset_index())
    # Zero extra columns in Results per task table (exactly 7 base columns without gaze)
    task_table = html_text.split('class="task-table">')[1].split("</table>")[0]
    thead = task_table.split("<thead>")[1].split("</thead>")[0]
    assert thead.count("<th ") == 7

    # Calm muted sub-note for storybook child lower body (65% out of view), chip stays Usable!
    assert "chip--ok" in task_table and "Usable" in task_table
    assert "Child&#x27;s lower body was out of view for 65% of this task" in html_text
    # Rare upper-body note for grocery (upper_body_vis_parent=0.60 -> 40% hidden)
    assert "Upper body was partly hidden for 40% of this task" in html_text
    # Reassuring clips header + Hidden body parts bullet in Notes
    assert "left undrawn on purpose" in html_text
    assert "<strong>Hidden body parts</strong>" in html_text

    # Both lower bodies out of view -> plural calm note; both visible -> no vis sub-note
    from video_analysis.session_report import _visibility_note

    both_low = _visibility_note(
        pd.Series(
            {
                "upper_body_vis_parent": 0.92,
                "upper_body_vis_child": 0.90,
                "lower_body_vis_parent": 0.30,
                "lower_body_vis_child": 0.25,
            }
        )
    )
    assert "Lower bodies were out of view for much of this task" in both_low
    all_visible = _visibility_note(
        pd.Series(
            {
                "upper_body_vis_parent": 0.95,
                "upper_body_vis_child": 0.94,
                "lower_body_vis_parent": 0.80,
                "lower_body_vis_child": 0.75,
            }
        )
    )
    assert all_visible == ""


# ---------------------------------------------------------------------------
# 6. Zero torch / transformers / safetensors import isolation test
# ---------------------------------------------------------------------------


def test_pr2_modules_run_with_torch_transformers_safetensors_blocked() -> None:
    """Confirm all PR 2 modules import and execute cleanly with ML stacks blocked."""
    code = (
        "import sys\n"
        "for mod in ('torch', 'transformers', 'safetensors'):\n"
        "    sys.modules[mod] = None\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from video_inference import visibility, topdown_refine, detection_cache\n"
        "from gaze_analysis import depth_metric\n"
        "from video_analysis import gaze_metrics, pose_metrics, session_report\n"
        "h = np.zeros((1, 17, 64, 48), dtype=np.float32)\n"
        "h[0, :, 32, 24] = 0.9\n"
        "kps, stats = topdown_refine.decode_heatmaps(h, np.array([[0, 0, 100, 200]], np.float32), return_stats=True)\n"
        "assert kps.shape == (1, 17, 3) and 'hess_curv' in stats\n"
        "assert detection_cache.attach_yolo26_sigma_hook(object()) is None\n"
        "df = pd.DataFrame([{'frame_idx': 0, 'timestamp_s': 0.0, 'track_id': 0, 'track_label': 'parent', "
        "'keypoint_name': f'kp_{k:03d}', 'x_m': 100.0 + k, 'y_m': 100.0 + k * 5.0, 'z_m': 0.0, 'keypoint_confidence': 0.9} for k in range(17)])\n"
        "out = visibility.score_pose_visibility(df, image_size=(640, 480))\n"
        "assert len(out) == 17 and (out['vis_state'] == 'visible').all()\n"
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

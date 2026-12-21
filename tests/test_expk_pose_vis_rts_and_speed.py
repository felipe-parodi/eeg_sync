"""Pure-CPU regression tests for Exp K PR B.

Covers:
1. Upper-body ViTPose jump & L<->R un-swap guards + vectorized prep & prefetch.
2. Upper-body visibility.py fixes (all-17 g_vel, torso/shoulder/hip g_stretch,
   upper-body/hip g_lr, upper-body/head g_steal, upper-body w_box & 20 px
   below-box cap, Pillar 3 after Pillars 4 & 5, symmetric edge ramp, zero
   RuntimeWarning, vectorized Tier-2 depth weight equivalence).
3. Close-contact RTS: decoupled 2x2 exact numerical equivalence (< 1e-11),
   [0, W-1] x [0, H-1] OOB clamp (valid + bridged + CLI frames auto-probe),
   and min_diag + area-ratio giant-box jump-segment splitting.
4. Temporal smoothing: 46x batched EMA exact equivalence, vectorized bbox
   height lookup equivalence, and Polars / pandas-fallback CSV I/O.
5. GPU/batching helpers: deferred _Yolo26SigmaHook .cpu(), awiros_head FP16
   autocast + FP32 postprocess, batched SigLIP 2 intrusion prescan, and
   race-free per-camera atomic merge.
6. Zero torch/transformers/safetensors import-time dependency.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import threading
import types
import warnings
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from video_analysis import temporal_smooth
from video_analysis.temporal_smooth import (
    _apply_weighted_ema,
    _apply_weighted_ema_batched,
    _build_bbox_height_lookup,
    _lookup_bbox_heights,
    fast_read_csv,
    fast_write_csv,
    smooth_pose_3d,
)
from video_inference import awiros_head, close_contact
from video_inference.close_contact import (
    _rts_smooth_continuous_segment,
    _split_person_jump_segments,
    rts_smooth_keypoints,
    smooth_pose_table_rts,
)
from video_inference.detection_cache import _Yolo26SigmaHook, build_detection_cache
from video_inference.intrusion_prescan import (
    build_arg_parser as prescan_arg_parser,
)
from video_inference.intrusion_prescan import (
    camera_intrusion_output_path,
    merge_suspected_intrusion_files,
    score_candidate_frames_batched,
    write_suspected_intrusions,
)
from video_inference.intrusion_prescan import (
    main as prescan_main,
)
from video_inference.topdown_refine import (
    fuse_person_keypoints,
    refine_pose_table,
)
from video_inference.visibility import (
    compute_bbox_containment_weight,
    compute_depth_weight,
    compute_frame_edge_weight,
    compute_kinematic_gate,
    score_pose_visibility,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _upright_skeleton(
    cx: float = 250.0,
    top_y: float = 100.0,
    scale: float = 1.0,
    conf: float = 0.90,
) -> np.ndarray:
    """Create a clean upright COCO-17 skeleton (17, 3)."""
    rel = np.array(
        [
            [0.0, 0.0],  # 0 nose
            [-6.0, -5.0],  # 1 left eye
            [6.0, -5.0],  # 2 right eye
            [-12.0, -2.0],  # 3 left ear
            [12.0, -2.0],  # 4 right ear
            [-28.0, 35.0],  # 5 left shoulder
            [28.0, 35.0],  # 6 right shoulder
            [-36.0, 85.0],  # 7 left elbow
            [36.0, 85.0],  # 8 right elbow
            [-42.0, 130.0],  # 9 left wrist
            [42.0, 130.0],  # 10 right wrist
            [-20.0, 125.0],  # 11 left hip
            [20.0, 125.0],  # 12 right hip
            [-22.0, 195.0],  # 13 left knee
            [22.0, 195.0],  # 14 right knee
            [-24.0, 265.0],  # 15 left ankle
            [24.0, 265.0],  # 16 right ankle
        ],
        dtype=np.float64,
    )
    out = np.zeros((17, 3), dtype=np.float64)
    out[:, :2] = rel * scale + np.array([cx, top_y])
    out[:, 2] = conf
    return out


def _box_from_kps(kps: np.ndarray, pad: float = 14.0) -> np.ndarray:
    return np.array(
        [
            float(np.nanmin(kps[:, 0]) - pad),
            float(np.nanmin(kps[:, 1]) - pad),
            float(np.nanmax(kps[:, 0]) + pad),
            float(np.nanmax(kps[:, 1]) + pad),
        ],
        dtype=np.float64,
    )


def _reference_4x4_rts_segment(
    obs: np.ndarray,
    conf: np.ndarray,
    valid: np.ndarray,
    dt_ratios: np.ndarray,
    *,
    sigma: float,
    q_acc: float,
) -> np.ndarray:
    """Exact 4x4 np.linalg.inv Joseph-form Kalman + RTS reference smoother."""
    n_frames = len(obs)
    if n_frames == 0:
        return obs.astype(np.float32, copy=True)
    obs_fin = np.isfinite(obs[:, 0]) & np.isfinite(obs[:, 1])
    valid_eff = valid & obs_fin
    if not np.any(valid_eff):
        return obs.astype(np.float32, copy=True)

    first_valid = int(np.argmax(valid_eff))
    h_mat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    eye4 = np.eye(4, dtype=np.float64)

    x_filt = np.zeros((n_frames, 4), dtype=np.float64)
    p_filt = np.zeros((n_frames, 4, 4), dtype=np.float64)
    x_pred = np.zeros((n_frames, 4), dtype=np.float64)
    p_pred = np.zeros((n_frames, 4, 4), dtype=np.float64)
    f_steps = np.zeros((n_frames, 4, 4), dtype=np.float64)

    x_cur = np.array(
        [obs[first_valid, 0], obs[first_valid, 1], 0.0, 0.0], dtype=np.float64
    )
    p_cur = np.diag([400.0, 400.0, 100.0, 100.0]).astype(np.float64)

    for t in range(n_frames):
        if t == 0:
            f_t = eye4
            xp = x_cur.copy()
            pp = p_cur.copy()
        else:
            h = max(float(dt_ratios[t]), 1e-3)
            h2 = h * h
            h3 = h2 * h
            h4 = h2 * h2
            f_t = np.array(
                [
                    [1.0, 0.0, h, 0.0],
                    [0.0, 1.0, 0.0, h],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            q_t = float(q_acc) * np.array(
                [
                    [0.25 * h4, 0.0, 0.5 * h3, 0.0],
                    [0.0, 0.25 * h4, 0.0, 0.5 * h3],
                    [0.5 * h3, 0.0, h2, 0.0],
                    [0.0, 0.5 * h3, 0.0, h2],
                ],
                dtype=np.float64,
            )
            xp = f_t @ x_cur
            pp = f_t @ p_cur @ f_t.T + q_t
        f_steps[t] = f_t
        x_pred[t] = xp
        p_pred[t] = pp

        if valid_eff[t]:
            c_raw = float(conf[t])
            c_val = c_raw if (np.isfinite(c_raw) and c_raw > 0.05) else 0.05
            r_var = (float(sigma) / c_val) ** 2
            r_mat = np.diag([r_var, r_var])
            s_mat = h_mat @ pp @ h_mat.T + r_mat
            k_gain = pp @ h_mat.T @ np.linalg.inv(s_mat)
            innov = obs[t] - h_mat @ xp
            x_cur = xp + k_gain @ innov
            ikh = eye4 - k_gain @ h_mat
            p_cur = ikh @ pp @ ikh.T + k_gain @ r_mat @ k_gain.T
        else:
            x_cur = xp
            p_cur = pp
        x_filt[t] = x_cur
        p_filt[t] = p_cur

    x_smooth = np.zeros_like(x_filt)
    x_smooth[-1] = x_filt[-1]
    for t in range(n_frames - 2, -1, -1):
        pp_next = p_pred[t + 1] + 1e-6 * eye4
        c_gain = p_filt[t] @ f_steps[t + 1].T @ np.linalg.inv(pp_next)
        x_smooth[t] = x_filt[t] + c_gain @ (x_smooth[t + 1] - x_pred[t + 1])

    return x_smooth[:, :2].astype(np.float64)


# ---------------------------------------------------------------------------
# 1. topdown_refine.py: upper-body jump guard, L<->R un-swap, prefetch prep
# ---------------------------------------------------------------------------


def test_topdown_refine_upper_body_jump_guard_and_lr_unswap() -> None:
    student = _upright_skeleton(cx=300.0, top_y=120.0, scale=1.0, conf=0.92)
    box = _box_from_kps(student, pad=25.0)
    bh = float(box[3] - box[1])
    bw = float(box[2] - box[0])
    box_scale = max(bw, bh)

    # 1a. Wild upper-body jumps (> 0.35 * box_scale) on nose/shoulder/wrist are
    # rejected even if still inside the box crop margin.
    refined = student.copy()
    refined[:, :2] += 3.0  # normal refinement everywhere
    jump = 0.42 * box_scale
    refined[0, 1] += jump  # nose snaps far down inside box
    refined[5, 1] += jump  # left shoulder snaps down inside box
    refined[10, 1] -= jump  # right wrist snaps way up inside box
    fused, used = fuse_person_keypoints(
        student,
        refined,
        box_height=bh,
        box_width=bw,
        box_xyxy=box,
    )
    assert used
    np.testing.assert_allclose(fused[0, :2], student[0, :2])
    np.testing.assert_allclose(fused[5, :2], student[5, :2])
    np.testing.assert_allclose(fused[10, :2], student[10, :2])
    # Modest refinement on elbow/hip still accepted
    np.testing.assert_allclose(fused[7, :2], refined[7, :2])
    np.testing.assert_allclose(fused[11, :2], refined[11, :2])

    # 1b. Upper-body L<->R swap (shoulders 5<->6, elbows 7<->8, wrists 9<->10) is
    # un-swapped back to the YOLO side before jump gating.
    swapped = student.copy()
    swapped[:, :2] += 2.0
    for a, b in ((5, 6), (7, 8), (9, 10)):
        swapped[a, :2], swapped[b, :2] = (
            swapped[b, :2].copy(),
            swapped[a, :2].copy(),
        )
    fused_unswap, used_unswap = fuse_person_keypoints(
        student,
        swapped,
        box_height=bh,
        box_width=bw,
        box_xyxy=box,
    )
    assert used_unswap
    for j in (5, 6, 7, 8, 9, 10):
        np.testing.assert_allclose(fused_unswap[j, :2], student[j, :2] + 2.0)


def test_refine_pose_table_vectorized_prep_and_async_prefetch() -> None:
    track_rows = []
    pose_rows = []

    for f_idx in range(4):
        for tid, cx in ((0, 200.0), (1, 420.0)):
            kps = _upright_skeleton(cx=cx, top_y=100.0, scale=0.8, conf=0.90)
            box = _box_from_kps(kps, pad=12.0)
            track_rows.append(
                {
                    "frame_idx": f_idx,
                    "timestamp_s": f_idx * 0.2,
                    "track_id": tid,
                    "bbox_x1": box[0],
                    "bbox_y1": box[1],
                    "bbox_x2": box[2],
                    "bbox_y2": box[3],
                }
            )
            for j in range(17):
                pose_rows.append(
                    {
                        "frame_idx": f_idx,
                        "timestamp_s": f_idx * 0.2,
                        "track_id": tid,
                        "keypoint_name": f"kp_{j:03d}",
                        "x_m": float(kps[j, 0]),
                        "y_m": float(kps[j, 1]),
                        "z_m": 0.0,
                        "keypoint_confidence": float(kps[j, 2]),
                    }
                )

    tracks_df = pd.DataFrame(track_rows)
    pose_df = pd.DataFrame(pose_rows)

    class _PrefetchRefiner:
        def __init__(self) -> None:
            self.submit_calls = 0
            self.run_calls = 0

        def _predict_batch(
            self, batch: list[tuple[int, np.ndarray]]
        ) -> list[np.ndarray]:
            out: list[np.ndarray] = []
            for _f_idx, boxes in batch:
                arr = np.zeros((len(boxes), 17, 3), dtype=np.float32)
                for idx, b in enumerate(boxes):
                    cx = 0.5 * (b[0] + b[2])
                    top = b[1] + 12.0
                    k = _upright_skeleton(cx=cx, top_y=top, scale=0.8, conf=0.95)
                    k[:, :2] += 1.5
                    arr[idx] = k
                out.append(arr)
            return out

        def __call__(self, batch: list[tuple[int, np.ndarray]]) -> list[np.ndarray]:
            return self._predict_batch(batch)

        def submit_prepare(self, batch: list[tuple[int, np.ndarray]]) -> Future[Any]:
            self.submit_calls += 1
            fut: Future[Any] = Future()
            fut.set_result(batch)
            return fut

        def run_prepared(self, fut: Future[Any]) -> list[np.ndarray]:
            self.run_calls += 1
            return self._predict_batch(fut.result())

    refiner = _PrefetchRefiner()
    refined_df, stats = refine_pose_table(
        tracks_df,
        pose_df,
        refiner,
        batch_frames=2,
    )
    assert refiner.submit_calls == 2
    assert refiner.run_calls == 2
    assert stats["persons_refined"] == 8
    assert stats["persons"] == 8
    np.testing.assert_allclose(
        refined_df["x_m"].to_numpy(), pose_df["x_m"].to_numpy() + 1.5, atol=1e-5
    )


# ---------------------------------------------------------------------------
# 2. visibility.py: upper-body guards, Pillar 3 after 4/5, edge, zero warning,
#    and vectorized Tier-2 depth weight equivalence
# ---------------------------------------------------------------------------


def test_visibility_upper_body_guards_velocity_stretch_lr_steal_and_box() -> None:
    n_fr = 15
    ts = np.arange(n_fr, dtype=np.float64) * 0.2
    seq = np.stack(
        [
            _upright_skeleton(cx=250.0, top_y=100.0, scale=1.0, conf=0.92)
            for _ in range(n_fr)
        ]
    )
    boxes = np.stack([_box_from_kps(seq[t], pad=16.0) for t in range(n_fr)])

    # Partner standing 130 px to the right
    partner_xy = np.stack(
        [
            _upright_skeleton(cx=380.0, top_y=100.0, scale=1.0, conf=0.92)[:, :2]
            for _ in range(n_fr)
        ]
    )
    partner_conf = np.full((n_fr, 17), 0.92, dtype=np.float64)

    # 2a. Pillar 4 g_vel on head (0..4), shoulder (5), hip (11): 120 px spike at t=5
    seq_vel = seq.copy()
    seq_vel[5, 0, :2] += np.array([120.0, -40.0])  # head nose spike
    seq_vel[5, 5, :2] += np.array([110.0, 20.0])  # left shoulder spike
    seq_vel[5, 11, :2] += np.array([105.0, -15.0])  # left hip spike
    _g_vel_tot, diag_vel = compute_kinematic_gate(
        seq_vel[:, :, :2], seq_vel[:, :, 2], ts, boxes=boxes
    )
    assert diag_vel["g_vel"][5, 0] < 0.25
    assert diag_vel["g_vel"][5, 5] < 0.25
    assert diag_vel["g_vel"][5, 11] < 0.25
    assert diag_vel["g_vel"][7, 0] == pytest.approx(1.0)

    # 2b. g_stretch on torso (5, 11), shoulders (5, 6), hips (11, 12)
    seq_str = seq.copy()
    # Pull left shoulder 180 px upward -> huge torso (5,11) & shoulder (5,6) stretch
    seq_str[6, 5, 1] -= 180.0
    _g_str_tot, diag_str = compute_kinematic_gate(
        seq_str[:, :, :2], seq_str[:, :, 2], ts, boxes=boxes
    )
    assert diag_str["g_stretch"][6, 5] < 0.20
    # Uncorrupted right shoulder stays clean
    assert diag_str["g_stretch"][6, 6] > 0.85

    # 2c. g_lr on upper body & hips: swap shoulders 5<->6, elbows 7<->8, wrists 9<->10, hips 11<->12
    seq_lr = seq.copy()
    for a, b in ((5, 6), (7, 8), (9, 10), (11, 12)):
        seq_lr[7, a, :2], seq_lr[7, b, :2] = (
            seq_lr[7, b, :2].copy(),
            seq_lr[7, a, :2].copy(),
        )
    _g_lr_tot, diag_lr = compute_kinematic_gate(
        seq_lr[:, :, :2], seq_lr[:, :, 2], ts, boxes=boxes
    )
    for j in (5, 6, 7, 8, 9, 10, 11, 12):
        assert diag_lr["g_lr"][7, j] < 0.50

    # 2d. g_steal on head (0..4) & upper body (5..12): 118 px head steal onto partner!
    seq_steal = seq.copy()
    seq_steal[8, 0, :2] = partner_xy[8, 0] + np.array([2.0, 1.0])
    seq_steal[8, 6, :2] = partner_xy[8, 5] + np.array([1.0, 2.0])
    _g_steal_tot, diag_steal = compute_kinematic_gate(
        seq_steal[:, :, :2],
        seq_steal[:, :, 2],
        ts,
        boxes=boxes,
        partner_xy=partner_xy,
        partner_conf=partner_conf,
    )
    assert diag_steal["g_steal"][8, 0] < 0.25
    assert diag_steal["g_steal"][8, 6] < 0.25
    assert diag_steal["g_steal"][8, 1] == pytest.approx(1.0)

    # 2e. w_box: tall 468 px box still kills 34 px below-box ankle via 20 px cap,
    # and upper body gently decays beyond out_frac=0.15.
    tall_box = np.array(
        [[100.0, 20.0, 300.0, 488.0]], dtype=np.float64
    )  # bh=468, bw=200
    k_box = _upright_skeleton(cx=200.0, top_y=80.0, scale=1.0)[:, :2][None, ...]
    k_box[0, 15] = [190.0, 522.0]  # 34 px below box (34/468=0.072 < 0.08, but > 20 px!)
    k_box[0, 10] = [345.0, 200.0]  # 45 px outside right (out_frac=45/468=0.096 <= 0.15)
    k_box[0, 9] = [5.0, 200.0]  # 95 px outside left (out_frac=95/468=0.203 > 0.15)
    w_box = compute_bbox_containment_weight(k_box, tall_box)
    assert w_box[0, 15] == 0.0
    assert w_box[0, 10] == pytest.approx(1.0)
    assert 0.50 < w_box[0, 9] < 0.95


def test_visibility_pillar3_after_pillar4_symmetric_edge_zero_warnings_and_depth_eq() -> (
    None
):
    # 2f. Pillar 3 g_hier runs AFTER Pillars 4 & 5:
    # Knee (13) has raw conf=0.90 but jumps 135 px -> killed by P4 g_vel.
    # Distal ankle (15) stays near its normal position (no velocity spike of its own),
    # yet must be attenuated by Pillar 3 because its parent knee was killed!
    n_fr = 12
    ts = np.arange(n_fr, dtype=np.float64) * 0.2
    seq = np.stack(
        [
            _upright_skeleton(cx=250.0, top_y=100.0, scale=1.0, conf=0.90)
            for _ in range(n_fr)
        ]
    )
    boxes = np.stack([_box_from_kps(seq[t], pad=16.0) for t in range(n_fr)])
    seq[6, 13, :2] += np.array([135.0, -25.0])  # wild knee jump at t=6
    g_kin, diag = compute_kinematic_gate(seq[:, :, :2], seq[:, :, 2], ts, boxes=boxes)
    assert diag["g_vel"][6, 13] < 0.20
    assert diag["g_hier"][6, 15] < 0.45
    assert g_kin[6, 15] < 0.45

    # 2g. Symmetric exact frame boundaries (0, W, H) -> 0.50 soft ramp, not OOB
    xy_edge = np.full((1, 17, 2), 200.0, dtype=np.float64)
    xy_edge[0, 0] = [0.0, 200.0]
    xy_edge[0, 1] = [854.0, 200.0]
    xy_edge[0, 2] = [200.0, 0.0]
    xy_edge[0, 3] = [200.0, 480.0]
    xy_edge[0, 4] = [-0.1, 200.0]
    xy_edge[0, 5] = [854.1, 200.0]
    xy_edge[0, 6] = [200.0, 480.1]
    w_edge, oob = compute_frame_edge_weight(xy_edge, (854, 480))
    for j in (0, 1, 2, 3):
        assert not oob[0, j]
        assert w_edge[0, j] == pytest.approx(0.50)
    for j in (4, 5, 6):
        assert oob[0, j]
        assert w_edge[0, j] == 0.0

    # 2h. Zero RuntimeWarning on sparse / all-NaN slices
    sparse_xy = np.full((5, 17, 2), np.nan, dtype=np.float64)
    sparse_conf = np.zeros((5, 17), dtype=np.float64)
    sparse_xy[2, 0] = [200.0, 150.0]
    sparse_conf[2, 0] = 0.8
    sparse_ts = np.arange(5, dtype=np.float64) * 0.2
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _ = compute_kinematic_gate(
            sparse_xy, sparse_conf, sparse_ts, boxes=np.full((5, 4), np.nan)
        )
        # Also exercise score_pose_visibility end-to-end with sparse NaN rows
        rows = []
        for f in range(3):
            for j in range(17):
                rows.append(
                    {
                        "frame_idx": f,
                        "timestamp_s": f * 0.2,
                        "track_id": 0,
                        "keypoint_name": f"kp_{j:03d}",
                        "x_m": np.nan if f != 1 or j > 0 else 200.0,
                        "y_m": np.nan if f != 1 or j > 0 else 150.0,
                        "z_m": 0.0,
                        "keypoint_confidence": 0.0 if f != 1 or j > 0 else 0.8,
                    }
                )
        _ = score_pose_visibility(pd.DataFrame(rows), image_size=(854, 480))

    # 2i. Vectorized Tier-2 compute_depth_weight numerical equivalence (< 1e-12)
    rng = np.random.default_rng(42)
    t_len = 90
    timestamps = np.cumsum(rng.uniform(0.15, 0.35, size=t_len))
    timestamps[45:] += 4.0  # 4-second gap
    kp_z = rng.uniform(1.2, 3.8, size=(t_len, 17))
    kp_z[rng.random((t_len, 17)) < 0.22] = np.nan
    kp_conf = rng.uniform(0.1, 0.99, size=(t_len, 17))

    w_fast = compute_depth_weight(
        kp_z,
        timestamps=timestamps,
        conf=kp_conf,
        ref_conf_thr=0.35,
        temporal_half_window_s=0.6,
    )

    # Scalar reference implementation using np.percentile(..., 75) & np.median
    z_ref_raw = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        hs_z = kp_z[t, :7]
        hs_c = kp_conf[t, :7]
        vals = hs_z[np.isfinite(hs_z) & (hs_z > 0.0) & (hs_c >= 0.35)]
        if vals.size:
            z_ref_raw[t] = float(np.percentile(vals, 75))
    z_ref = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        m = np.abs(timestamps - timestamps[t]) <= 0.6 + 1e-9
        vals = z_ref_raw[m]
        vals = vals[np.isfinite(vals)]
        z_ref[t] = float(np.median(vals)) if vals.size else z_ref_raw[t]
    tau_bg = np.full(17, 0.30, dtype=np.float64)
    tau_bg[[13, 14, 15, 16]] = 0.55
    valid = (
        np.isfinite(kp_z)
        & (kp_z > 0.0)
        & np.isfinite(z_ref)[:, None]
        & (z_ref[:, None] > 0.0)
    )
    dz = np.where(valid, kp_z - z_ref[:, None], 0.0)
    e_fg = np.maximum(0.0, (-dz) - 0.20) / 0.25
    e_bg = np.maximum(0.0, dz - tau_bg[None, :]) / 0.35
    w_ref = np.where(
        valid, np.clip(np.exp(-1.5 * (np.maximum(e_fg, e_bg) ** 2)), 0.0, 1.0), 1.0
    )

    np.testing.assert_allclose(w_fast, w_ref, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. close_contact.py: decoupled 2x2 RTS equivalence, OOB clamp, jump split
# ---------------------------------------------------------------------------


def test_rts_decoupled_2x2_numerical_equivalence_and_oob_clamp(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    for t_len in (1, 2, 12, 80):
        dt_ratios = rng.uniform(0.7, 1.8, size=t_len)
        dt_ratios[0] = 1.0
        ts = np.cumsum(dt_ratios * 0.2)
        true_x = 120.0 + 35.0 * ts + 8.0 * np.sin(ts)
        true_y = 200.0 - 12.0 * ts + 6.0 * np.cos(0.7 * ts)
        obs = np.stack([true_x, true_y], axis=-1) + rng.normal(
            0.0, 2.5, size=(t_len, 2)
        )
        conf = rng.uniform(0.25, 0.99, size=t_len)
        valid = np.ones(t_len, dtype=bool)
        if t_len >= 12:
            valid[4:7] = False
            obs[4:7] = np.nan
        if t_len >= 40:
            valid[25:30] = False
            obs[25:30] = np.nan

        fast = _rts_smooth_continuous_segment(
            obs, conf, valid, dt_ratios, sigma=4.0, q_acc=20.0, out_dtype=np.float64
        )
        ref = _reference_4x4_rts_segment(
            obs, conf, valid, dt_ratios, sigma=4.0, q_acc=20.0
        )
        np.testing.assert_allclose(fast, ref, rtol=0.0, atol=1e-11, equal_nan=True)

    # OOB clamp on both valid and bridged coordinates
    t_len = 15
    ts = np.arange(t_len, dtype=np.float64) * 0.2
    kps = np.stack(
        [
            _upright_skeleton(cx=250.0, top_y=120.0, scale=0.8, conf=0.90)
            for _ in range(t_len)
        ]
    )
    # Drive nose cleanly toward x=0 and y=479 then leave a 3-frame bridged gap at t=6..8
    # whose constant-velocity RTS curve overshoots < 0 and > 479!
    kps[0:6, 0, 0] = [62.0, 50.0, 38.0, 26.0, 14.0, 2.0]
    kps[9:15, 0, 0] = [2.0, 12.0, 22.0, 32.0, 42.0, 52.0]
    kps[0:6, 0, 1] = [418.0, 430.0, 442.0, 454.0, 466.0, 478.0]
    kps[9:15, 0, 1] = [478.0, 468.0, 458.0, 448.0, 438.0, 428.0]
    kps[6:9, 0, :2] = np.nan
    kps[6:9, 0, 2] = 0.0

    unclamped, _ = rts_smooth_keypoints(
        kps,
        timestamps_s=ts,
        bone_ratio_thresh=10.0,
        vel_body_h_thresh=10.0,
        image_size=None,
    )
    assert np.all(np.isfinite(unclamped[6:9, 0, :2]))
    assert float(np.nanmin(unclamped[:, 0, 0])) < 0.0
    assert float(np.nanmax(unclamped[:, 0, 1])) > 479.0

    clamped, _ = rts_smooth_keypoints(
        kps,
        timestamps_s=ts,
        bone_ratio_thresh=10.0,
        vel_body_h_thresh=10.0,
        image_size=(854, 480),
    )
    assert np.all(np.isfinite(clamped[6:9, 0, :2]))
    fin_x = clamped[:, :, 0][np.isfinite(clamped[:, :, 0])]
    fin_y = clamped[:, :, 1][np.isfinite(clamped[:, :, 1])]
    assert float(fin_x.min()) >= 0.0 and float(fin_x.max()) <= 853.0
    assert float(fin_y.min()) >= 0.0 and float(fin_y.max()) <= 479.0

    # End-to-end smooth_pose_table_rts + CLI auto-probe from frames/
    cam_dir = tmp_path / "camera_a"
    frames_dir = cam_dir / "frames"
    frames_dir.mkdir(parents=True)
    cv2.imwrite(
        str(frames_dir / "frame_000000.jpg"), np.zeros((480, 854, 3), dtype=np.uint8)
    )

    rows = []
    for t in range(t_len):
        for j in range(17):
            rows.append(
                {
                    "frame_idx": t,
                    "timestamp_s": float(ts[t]),
                    "track_id": 0,
                    "keypoint_name": f"kp_{j:03d}",
                    "x_m": float(kps[t, j, 0]),
                    "y_m": float(kps[t, j, 1]),
                    "z_m": 0.0,
                    "keypoint_confidence": float(kps[t, j, 2]),
                }
            )
    pose_df = pd.DataFrame(rows)
    out_df, _ = smooth_pose_table_rts(
        pose_df,
        bone_ratio_thresh=10.0,
        vel_body_h_thresh=10.0,
        image_size=(854, 480),
    )
    fx = out_df["x_m"].to_numpy(dtype=float)
    fy = out_df["y_m"].to_numpy(dtype=float)
    assert float(np.nanmin(fx)) >= 0.0 and float(np.nanmax(fx)) <= 853.0
    assert float(np.nanmin(fy)) >= 0.0 and float(np.nanmax(fy)) <= 479.0

    # CLI auto-probing of frames/ when --image-size is omitted
    pose_csv = cam_dir / "pose_3d_refined.csv"
    pose_df.to_csv(pose_csv, index=False)
    close_contact.main(
        [
            "--camera-dir",
            str(cam_dir),
            "--pose-input",
            "pose_3d_refined.csv",
            "--pose-output",
            "pose_3d_rts.csv",
            "--bone-ratio-thresh",
            "10.0",
            "--vel-body-h-thresh",
            "10.0",
        ]
    )
    cli_df = pd.read_csv(cam_dir / "pose_3d_rts.csv")
    assert (
        float(np.nanmin(cli_df["x_m"])) >= 0.0
        and float(np.nanmax(cli_df["x_m"])) <= 853.0
    )
    assert (
        float(np.nanmin(cli_df["y_m"])) >= 0.0
        and float(np.nanmax(cli_df["y_m"])) <= 479.0
    )


def test_split_person_jump_segments_giant_box_and_min_diag() -> None:
    # 1. Giant overlapping box hijack (area_ratio = 6.0 > 2.5, center jumps 0.48 * min_diag)
    # Under old max(diag0, diag1), 0.48 * min_diag was only ~0.22 * max_diag and did NOT split!
    boxes = np.zeros((10, 4), dtype=np.float64)
    kps = np.zeros((10, 17, 3), dtype=np.float64)
    for t in range(5):
        kps[t] = _upright_skeleton(cx=200.0, top_y=150.0, scale=0.6, conf=0.90)
        boxes[t] = [
            150.0,
            140.0,
            250.0,
            340.0,
        ]  # 100x200, diag=223.6, center=(200, 240)
    for t in range(5, 10):
        # Giant overlapping box 300x400, center=(300, 280) -> dist=107.7 px
        # 107.7 / min_diag(223.6) = 0.48 > 0.35, area_ratio = 120000/20000 = 6.0 > 2.5!
        kps[t] = _upright_skeleton(cx=300.0, top_y=100.0, scale=1.2, conf=0.90)
        boxes[t] = [150.0, 80.0, 450.0, 480.0]

    present = np.ones(10, dtype=bool)
    valid = np.ones((10, 17), dtype=bool)
    frame_h = boxes[:, 3] - boxes[:, 1]
    segs = _split_person_jump_segments([(0, 10)], present, boxes, kps, valid, frame_h)
    assert segs == [(0, 5), (5, 10)]

    # Verify RTS produces zero cross-jump Gibbs overshoot on frame 4!
    ts = np.arange(10, dtype=np.float64) * 0.2
    smoothed, _ = rts_smooth_keypoints(kps, boxes=boxes, timestamps_s=ts)
    assert abs(float(smoothed[4, 0, 0]) - 200.0) < 1.0
    assert abs(float(smoothed[5, 0, 0]) - 300.0) < 1.0

    # 2. Stationary skeleton with single-frame box jitter must NOT split
    stat_kps = np.stack(
        [
            _upright_skeleton(cx=250.0, top_y=120.0, scale=0.9, conf=0.90)
            for _ in range(8)
        ]
    )
    stat_boxes = np.tile(np.array([180.0, 100.0, 320.0, 380.0]), (8, 1))
    stat_boxes[4] = [240.0, 200.0, 260.0, 220.0]  # tiny 20x20 glitch box
    segs_stat = _split_person_jump_segments(
        [(0, 8)],
        np.ones(8, dtype=bool),
        stat_boxes,
        stat_kps,
        np.ones((8, 17), dtype=bool),
        stat_boxes[:, 3] - stat_boxes[:, 1],
    )
    assert segs_stat == [(0, 8)]


# ---------------------------------------------------------------------------
# 4. temporal_smooth.py: batched EMA & lookup exact equivalence + Polars/pandas
# ---------------------------------------------------------------------------


def test_temporal_smooth_batched_ema_lookup_and_csv_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(7)
    n_t = 60
    ts = np.cumsum(rng.uniform(0.18, 0.24, size=n_t))
    ts[30:] += 3.0  # gap > max_gap
    vals = rng.normal(300.0, 25.0, size=(n_t, 51))
    weights = rng.uniform(0.1, 1.0, size=(n_t, 51))
    breaks = np.zeros((n_t - 1, 51), dtype=bool)
    breaks[29, :] = True  # gap break across t=29 -> t=30
    breaks[10, 0:9] = True  # extra per-channel break

    batched = _apply_weighted_ema_batched(
        vals, weights, breaks, tau=0.15, timestamps=ts
    )
    scalar = np.empty_like(vals)
    for ch in range(51):
        cuts = [0, *(np.flatnonzero(breaks[:, ch]) + 1).tolist(), n_t]
        for s_i, e_i in zip(cuts[:-1], cuts[1:]):
            scalar[s_i:e_i, ch] = _apply_weighted_ema(
                vals[s_i:e_i, ch],
                weights[s_i:e_i, ch],
                tau=0.15,
                timestamps=ts[s_i:e_i],
                max_gap=0.0,
            )
    np.testing.assert_allclose(batched, scalar, rtol=0.0, atol=1e-12)

    # Compare vectorized _lookup_bbox_heights against naive linear search
    tracks_bh = pd.DataFrame(
        {
            "track_id": [0] * 6,
            "timestamp_s": [0.0, 0.2, 0.4, 0.8, 1.0, 1.5],
            "bbox_y1": [100.0] * 6,
            "bbox_y2": [300.0, 310.0, 305.0, 290.0, 295.0, 320.0],
        }
    )
    lookup = _build_bbox_height_lookup(tracks_bh)
    t_track, h_track, med_bh = lookup[0]
    t_query = np.array(
        [-0.05, 0.0, 0.19, 0.30, 0.55, 0.81, 1.49, 2.5], dtype=np.float64
    )
    fast_bh = _lookup_bbox_heights(0, t_query, lookup, max_dt=0.05)
    assert fast_bh is not None
    naive_bh = np.full(len(t_query), med_bh, dtype=np.float64)
    for i, tq in enumerate(np.round(t_query, 6)):
        pos = int(np.searchsorted(t_track, tq))
        best_dt = float("inf")
        best_h = med_bh
        if pos < len(t_track):
            d = abs(float(t_track[pos]) - float(tq))
            if d <= 0.05 + 1e-9:
                best_dt = d
                best_h = float(h_track[pos])
        if pos > 0:
            d = abs(float(tq) - float(t_track[pos - 1]))
            if d < best_dt and d <= 0.05 + 1e-9:
                best_h = float(h_track[pos - 1])
        naive_bh[i] = best_h
    np.testing.assert_array_equal(fast_bh, naive_bh)

    # Verify full smooth_pose_3d preserves exact columns & row count across tracks
    bh = rng.uniform(120.0, 280.0, size=n_t)
    confs = rng.uniform(0.0, 1.0, size=(n_t, 17))
    vis_w = rng.uniform(0.0, 1.0, size=(n_t, 17))
    rows = []
    track_rows = []
    for tid in (0, 1):
        for i in range(n_t):
            track_rows.append(
                {
                    "frame_idx": i,
                    "timestamp_s": float(ts[i]),
                    "track_id": tid,
                    "bbox_x1": 100.0,
                    "bbox_y1": 100.0,
                    "bbox_x2": 200.0,
                    "bbox_y2": 100.0 + float(bh[i]),
                }
            )
            for j in range(17):
                rows.append(
                    {
                        "frame_idx": i,
                        "timestamp_s": float(ts[i]),
                        "track_id": tid,
                        "keypoint_name": f"kp_{j:03d}",
                        "x_m": float(vals[i, 3 * j]),
                        "y_m": float(vals[i, 3 * j + 1]),
                        "z_m": float(vals[i, 3 * j + 2]),
                        "keypoint_confidence": float(confs[i, j]),
                        "visibility_score": float(vis_w[i, j]),
                    }
                )
    pose_df = pd.DataFrame(rows)
    tracks_df = pd.DataFrame(track_rows)
    smoothed = smooth_pose_3d(pose_df, tau=0.15, conf_gate=0.35, tracks_df=tracks_df)
    assert len(smoothed) == len(pose_df)
    assert list(smoothed.columns) == list(pose_df.columns)

    # fast_write_csv / fast_read_csv roundtrip with Polars (if installed) AND pandas fallback
    csv_path = tmp_path / "roundtrip.csv"
    df_rt = pd.DataFrame(
        {
            "frame_idx": [0, 1, 2],
            "timestamp_s": [0.0, 0.2, 0.4],
            "keypoint_name": ["kp_000", "kp_001", "kp_002"],
            "x_m": [123.5, np.nan, 456.25],
            "flag": [True, False, True],
        }
    )
    fast_write_csv(df_rt, csv_path)
    loaded_fast = fast_read_csv(csv_path)
    pd.testing.assert_frame_equal(loaded_fast, df_rt, check_dtype=False)

    # Force pandas fallback (pl = None)
    monkeypatch.setattr(temporal_smooth, "pl", None)
    csv_fb = tmp_path / "fallback.csv"
    fast_write_csv(df_rt, csv_fb)
    loaded_fb = fast_read_csv(csv_fb)
    pd.testing.assert_frame_equal(loaded_fb, df_rt, check_dtype=False)


# ---------------------------------------------------------------------------
# 5. detection_cache, awiros_head FP16 autocast, batched intrusion_prescan
# ---------------------------------------------------------------------------


def test_detection_cache_deferred_sigma_hook_and_default_batch_size() -> None:
    sig = inspect.signature(build_detection_cache)
    assert sig.parameters["batch_size"].default == 32

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, tracker: list[str]) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self._tracker = tracker

        def detach(self) -> _FakeTensor:
            return _FakeTensor(self._arr, self._tracker)

        def float(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            self._tracker.append("cpu")
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _DummyHandle:
        def remove(self) -> None:
            pass

    class _DummyMod:
        def register_forward_hook(self, _fn: Any) -> _DummyHandle:
            return _DummyHandle()

    hook = _Yolo26SigmaHook(_DummyMod(), [_DummyMod()], [_DummyMod()])
    cpu_calls: list[str] = []

    y_arr = np.zeros((1, 4, 6), dtype=np.float32)
    y_arr[0, 0, 4] = 0.85
    y_arr[0, 0, 5] = 0.0
    sig_arr = np.full((1, 4, 17, 2), 6.0, dtype=np.float32)
    hook._last_batch_y_tensor = _FakeTensor(y_arr, cpu_calls)
    hook._last_batch_sigma_tensor = _FakeTensor(sig_arr, cpu_calls)
    hook.last_input_hw = (480.0, 640.0)
    assert cpu_calls == []  # deferred until extract_for_results()!

    class _FakeBoxes:
        conf = _FakeTensor(np.array([0.85], dtype=np.float32), [])

    class _FakeResult:
        boxes = _FakeBoxes()

    imgs = [np.zeros((480, 640, 3), dtype=np.uint8)]
    extracted = hook.extract_for_results(imgs, [_FakeResult()], conf_thr=0.25)
    assert extracted is not None
    assert len(cpu_calls) == 2
    assert extracted[0].shape == (1, 17, 2)
    np.testing.assert_allclose(extracted[0].astype(np.float32), 6.0)
    assert hook._last_batch_y_tensor is None
    assert hook._last_batch_sigma_tensor is None


def test_awiros_head_fp16_autocast_on_cuda_and_fp32_postprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _FakeTorchTensor:
        def __init__(
            self, arr: np.ndarray, dtype: str = "float32", device: str = "cpu"
        ):
            self._arr = np.asarray(arr)
            self.dtype = dtype
            self.device = device

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def pin_memory(self) -> _FakeTorchTensor:
            events.append("pin_memory")
            return self

        def to(
            self,
            device: str = "cpu",
            dtype: str = "float32",
            non_blocking: bool = False,
        ) -> _FakeTorchTensor:
            events.append(f"to:{device}:{non_blocking}")
            return _FakeTorchTensor(
                self._arr.astype(np.float32), dtype=dtype, device=device
            )

        def permute(self, *dims: int) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                np.transpose(self._arr, dims), dtype=self.dtype, device=self.device
            )

        def __truediv__(self, other: float) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                self._arr / other, dtype=self.dtype, device=self.device
            )

        def float(self) -> _FakeTorchTensor:
            events.append(f"float:{self.dtype}")
            return _FakeTorchTensor(
                self._arr.astype(np.float32), dtype="float32", device=self.device
            )

        def sigmoid(self) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                1.0 / (1.0 + np.exp(-self._arr)), dtype=self.dtype, device=self.device
            )

        def reshape(self, *shape: int) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                self._arr.reshape(*shape), dtype=self.dtype, device=self.device
            )

        def __mod__(self, other: int) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                self._arr % other, dtype="int64", device=self.device
            )

        def __floordiv__(self, other: int) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                self._arr // other, dtype="int64", device=self.device
            )

        def unsqueeze(self, axis: int) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                np.expand_dims(self._arr, axis), dtype=self.dtype, device=self.device
            )

        def expand(self, *shape: int) -> _FakeTorchTensor:
            target = tuple(
                self._arr.shape[i] if s == -1 else s for i, s in enumerate(shape)
            )
            return _FakeTorchTensor(
                np.broadcast_to(self._arr, target).copy(),
                dtype=self.dtype,
                device=self.device,
            )

        def gather(self, dim: int, index: _FakeTorchTensor) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                np.take_along_axis(self._arr, index._arr, axis=dim),
                dtype=self.dtype,
                device=self.device,
            )

        def unbind(self, axis: int) -> tuple[_FakeTorchTensor, ...]:
            parts = np.moveaxis(self._arr, axis, 0)
            return tuple(
                _FakeTorchTensor(p, dtype=self.dtype, device=self.device) for p in parts
            )

        def __sub__(self, other: _FakeTorchTensor) -> _FakeTorchTensor:
            return _FakeTorchTensor(self._arr - other._arr, self.dtype, self.device)

        def __add__(self, other: _FakeTorchTensor) -> _FakeTorchTensor:
            return _FakeTorchTensor(self._arr + other._arr, self.dtype, self.device)

        def __rmul__(self, other: float) -> _FakeTorchTensor:
            return _FakeTorchTensor(other * self._arr, self.dtype, self.device)

        def clamp(self, lo: float, hi: float) -> _FakeTorchTensor:
            return _FakeTorchTensor(np.clip(self._arr, lo, hi), self.dtype, self.device)

        def detach(self) -> _FakeTorchTensor:
            return self

        def cpu(self) -> _FakeTorchTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Ctx:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def __enter__(self) -> None:
            events.append(f"enter:{self._tag}")

        def __exit__(self, *_a: Any) -> None:
            events.append(f"exit:{self._tag}")

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        cudnn=types.SimpleNamespace(benchmark=False)
    )
    fake_torch.from_numpy = lambda a: _FakeTorchTensor(a)  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: _Ctx("inference_mode")  # type: ignore[attr-defined]
    fake_torch.autocast = (  # type: ignore[attr-defined]
        lambda device_type, dtype: _Ctx(f"autocast:{device_type}:{dtype}")
    )

    def _fake_topk(t: _FakeTorchTensor, k: int, dim: int = -1) -> tuple[Any, Any]:
        idx = np.argsort(-t._arr, axis=dim)[:, :k]
        vals = np.take_along_axis(t._arr, idx, axis=dim)
        return _FakeTorchTensor(vals, t.dtype, t.device), _FakeTorchTensor(
            idx, "int64", t.device
        )

    fake_torch.topk = _fake_topk  # type: ignore[attr-defined]
    fake_torch.stack = (  # type: ignore[attr-defined]
        lambda seq, dim=-1: _FakeTorchTensor(
            np.stack([s._arr for s in seq], axis=dim), seq[0].dtype, seq[0].device
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeDetr:
        def __call__(self, pixel_values: Any) -> Any:
            events.append("forward")
            bs = pixel_values.shape[0]
            logits = np.full((bs, 4, 2), -5.0, dtype=np.float16)
            logits[:, 0, 0] = 4.0
            boxes = np.tile(
                np.array([[0.5, 0.5, 0.4, 0.6]], dtype=np.float16), (bs, 4, 1)
            )
            return types.SimpleNamespace(
                logits=_FakeTorchTensor(logits, dtype="float16", device="cuda:0"),
                pred_boxes=_FakeTorchTensor(boxes, dtype="float16", device="cuda:0"),
            )

    imgs = [np.zeros((100, 200, 3), dtype=np.uint8)]
    out = awiros_head.detect_persons_and_heads(
        _FakeDetr(), imgs, score_thr=0.5, device="cuda:0"
    )
    assert len(out) == 1
    assert len(out[0]["boxes"]) == 1
    assert fake_torch.backends.cudnn.benchmark is True
    assert "pin_memory" in events
    assert "enter:autocast:cuda:float16" in events
    assert "exit:autocast:cuda:float16" in events
    assert events.index("enter:autocast:cuda:float16") < events.index("forward")
    assert events.index("forward") < events.index("exit:autocast:cuda:float16")
    assert events.index("exit:autocast:cuda:float16") < events.index("float:float16")


def test_intrusion_prescan_batched_siglip_and_race_free_merge(tmp_path: Path) -> None:
    # 5a. Batched SigLIP 2 candidate scoring calls score_crops ONCE with bs=32
    calls: list[dict[str, Any]] = []

    class _FakeSigLIP:
        def score_crops(
            self,
            images_bgr: list[np.ndarray],
            boxes: list[np.ndarray],
            *,
            pad_frac: float = 0.10,
            batch_size: int = 32,
        ) -> Any:
            calls.append(
                {
                    "n_frames": len(images_bgr),
                    "counts": [len(b) for b in boxes],
                    "pad_frac": pad_frac,
                    "batch_size": batch_size,
                }
            )
            total = sum(len(b) for b in boxes)
            return types.SimpleNamespace(
                p_person_bank=np.linspace(0.5, 0.9, total, dtype=np.float32),
                pos_minus_neg_margin=np.linspace(1.0, 2.0, total, dtype=np.float32),
            )

    imgs = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
    boxes_per_frame = [
        np.zeros((2, 4), dtype=np.float32),
        np.zeros((3, 4), dtype=np.float32),
        np.zeros((2, 4), dtype=np.float32),
        np.zeros((4, 4), dtype=np.float32),
        np.zeros((3, 4), dtype=np.float32),
        np.zeros((1, 4), dtype=np.float32),
    ]
    p_by_f, m_by_f = score_candidate_frames_batched(
        _FakeSigLIP(), imgs, boxes_per_frame, [1, 3, 4], pad_frac=0.10, batch_size=32
    )
    assert len(calls) == 1
    assert calls[0]["n_frames"] == 3
    assert calls[0]["counts"] == [3, 4, 3]
    assert calls[0]["batch_size"] == 32
    assert list(p_by_f.keys()) == [1, 3, 4]
    assert len(p_by_f[1]) == 3 and len(p_by_f[3]) == 4 and len(p_by_f[4]) == 3
    assert m_by_f[3] is not None and len(m_by_f[3]) == 4

    # 5b. Per-camera output paths + atomic merge helper & CLI --merge-inputs
    pa = camera_intrusion_output_path(tmp_path, "camera_a")
    pb = camera_intrusion_output_path(tmp_path, "camera_b")
    assert pa.name == "suspected_intrusions_camera_a.json"
    assert pb.name == "suspected_intrusions_camera_b.json"

    write_suspected_intrusions(
        pa,
        [{"camera_id": "camera_a", "start_s": 10.0, "end_s": 20.0, "peak_people": 3}],
    )
    write_suspected_intrusions(
        pb,
        [{"camera_id": "camera_b", "start_s": 5.0, "end_s": 12.0, "peak_people": 3}],
    )
    missing = tmp_path / "does_not_exist.json"
    merged_out = tmp_path / "suspected_intrusions.json"
    combined = merge_suspected_intrusion_files([pb, missing, pa], merged_out)
    assert [w["camera_id"] for w in combined] == ["camera_a", "camera_b"]
    assert json.loads(merged_out.read_text(encoding="utf-8")) == combined

    cli_out = tmp_path / "cli_merged.json"
    prescan_main(["--merge-inputs", str(pb), str(pa), "--output", str(cli_out)])
    assert [
        w["camera_id"] for w in json.loads(cli_out.read_text(encoding="utf-8"))
    ] == [
        "camera_a",
        "camera_b",
    ]
    args = prescan_arg_parser().parse_args(
        ["--camera-dir", str(tmp_path), "--awiros-model", "a", "--siglip2-model", "s"]
    )
    assert args.siglip_batch_size == 32

    # 5c. Concurrent multi-threaded write_suspected_intrusions(..., merge_existing=True)
    shared_out = tmp_path / "shared_intrusions.json"
    errors: list[Exception] = []
    barrier = threading.Barrier(8)

    def _worker(cam_idx: int) -> None:
        try:
            barrier.wait()
            cam = f"cam_{cam_idx:02d}"
            write_suspected_intrusions(
                shared_out,
                [
                    {
                        "camera_id": cam,
                        "start_s": float(cam_idx * 10),
                        "end_s": float(cam_idx * 10 + 5),
                        "peak_people": 3,
                    }
                ],
                camera_id=cam,
                merge_existing=True,
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []
    final = json.loads(shared_out.read_text(encoding="utf-8"))
    assert [w["camera_id"] for w in final] == [f"cam_{i:02d}" for i in range(8)]


# ---------------------------------------------------------------------------
# 6. Pure-CPU import isolation check (torch/transformers/safetensors blocked)
# ---------------------------------------------------------------------------


def test_expk_prb_modules_import_and_run_without_torch_or_transformers() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys\n"
        "for m in ('torch', 'transformers', 'safetensors', 'ultralytics'):\n"
        "    sys.modules[m] = None\n"
        "import numpy as np\n"
        "from video_inference import (\n"
        "    topdown_refine, visibility, close_contact, detection_cache,\n"
        "    awiros_head, intrusion_prescan,\n"
        ")\n"
        "from video_analysis import temporal_smooth\n"
        "w, oob = visibility.compute_frame_edge_weight(np.zeros((1, 17, 2)), (640, 480))\n"
        "assert w.shape == (1, 17) and not oob.any()\n"
        "sm = close_contact._rts_smooth_continuous_segment(\n"
        "    np.array([[10.0, 20.0], [12.0, 22.0]]), np.array([0.9, 0.9]),\n"
        "    np.array([True, True]), np.array([1.0, 1.0]), sigma=4.0, q_acc=20.0,\n"
        ")\n"
        "assert sm.shape == (2, 2)\n"
        "out = temporal_smooth._apply_weighted_ema_batched(\n"
        "    np.ones((4, 3)), np.ones((4, 3)), np.zeros((3, 3), dtype=bool),\n"
        "    tau=0.15, timestamps=np.array([0.0, 0.2, 0.4, 0.6]),\n"
        ")\n"
        "assert out.shape == (4, 3)\n"
        "assert detection_cache.attach_yolo26_sigma_hook(object()) is None\n"
        "assert intrusion_prescan.format_mmss(65.0) == '01:05'\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

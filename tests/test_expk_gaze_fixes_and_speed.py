"""Pure-CPU regression tests for Exp K PR A (gaze & depth fixes + speedups).

Every test in this module runs purely on CPU and succeeds even when ``torch``,
``torchvision``, ``transformers``, and ``safetensors`` are blocked in
``sys.modules``.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import SessionBlock
from gaze_analysis.depth_metric import (
    DEFAULT_DA3_STRIDE,
    build_depth_cache_for_frames,
    load_depth_cache,
    save_depth_cache,
)
from gaze_analysis.depth_metric import (
    build_arg_parser as depth_arg_parser,
)
from gaze_analysis.gaze_categories import (
    build_frame_table,
    chance_shares,
    chance_shift_rows,
    classify_frames,
    gaze_categories,
    heatmap_overlap,
    load_gaze_heatmaps,
    prenormalize_heatmaps,
    save_gaze_heatmaps,
)
from gaze_analysis.gazelle_runner import _resolve_frame_paths as gazelle_resolve_paths
from gaze_analysis.head_bbox import _head_bbox_from_keypoints, extract_head_bboxes
from gaze_analysis.page_runner import _resolve_frame_paths as page_resolve_paths
from gaze_analysis.synchrony import compute_gaze_convergence
from portal.gaze_labels import sample_gaze_label_frames
from video_analysis.gaze_metrics import (
    _chance_convergence,
    _predict_depth_maps_for_frames,
    compute_per_block_gaze_metrics,
)
from video_analysis.gaze_snapshots import generate_block_snapshots

# ---------------------------------------------------------------------------
# 1. P0 Frame-Index Collision Fix across all 5 modules
# ---------------------------------------------------------------------------


def _build_collision_camera(tmp_path: Path) -> Path:
    """Create a camera where 0-based frame_idx=3000 (t=1200s) collides with
    time-grid round(600.0 * 5.0) == 3000 (t=600s).

    - t=600.0, 600.2 (frame_000001/02.jpg): solid RED  BGR=(0, 0, 255)
    - t=1200.0, 1200.2 (frame_003001/02.jpg): solid GREEN BGR=(0, 255, 0)
    """
    cam = tmp_path / "camera_a"
    frames_dir = cam / "frames"
    frames_dir.mkdir(parents=True)

    red = np.zeros((120, 160, 3), dtype=np.uint8)
    red[:, :] = (0, 0, 255)
    green = np.zeros((120, 160, 3), dtype=np.uint8)
    green[:, :] = (0, 255, 0)

    entries = [
        (0, 600.0, "frame_000001.jpg", red),
        (1, 600.2, "frame_000002.jpg", red),
        (3000, 1200.0, "frame_003001.jpg", green),
        (3001, 1200.2, "frame_003002.jpg", green),
    ]
    idx_rows = []
    for fidx, ts, name, img in entries:
        cv2.imwrite(str(frames_dir / name), img)
        idx_rows.append({"frame_idx": fidx, "timestamp_s": ts, "image_name": name})
    pd.DataFrame(idx_rows).to_csv(frames_dir / "frame_index.csv", index=False)
    return cam


def test_frame_index_collision_fix_all_five_modules(tmp_path: Path) -> None:
    """0-based frame_idx=3000 (t=1200s) must NEVER load grid key 3000 (t=600s)."""
    cam = _build_collision_camera(tmp_path)

    # 1 & 2. page_runner & gazelle_runner shared resolver
    query_0based = pd.DataFrame(
        [
            {"frame_idx": 0, "timestamp_s": 600.0},
            {"frame_idx": 3000, "timestamp_s": 1200.0},
            # Slight CSV rounding (+2 ms) must still match t=1200.2 via tolerance
            {"frame_idx": 3001, "timestamp_s": 1200.202},
            # Unextracted timestamp must NOT fall back to the colliding t=600s JPEG!
            {"frame_idx": 3002, "timestamp_s": 1200.6},
        ]
    )
    for resolver in (page_resolve_paths, gazelle_resolve_paths):
        resolved = resolver(cam, frame_rate=5.0, frame_timestamps=query_0based)
        assert resolved[0].name == "frame_000001.jpg"
        assert resolved[3000].name == "frame_003001.jpg"
        assert resolved[3001].name == "frame_003002.jpg"
        assert 3002 not in resolved

    # Legacy time-grid table (frame_idx=3000 actually at t=600.0) also resolves right!
    query_grid = pd.DataFrame([{"frame_idx": 3000, "timestamp_s": 600.0}])
    resolved_grid = gazelle_resolve_paths(
        cam, frame_rate=5.0, frame_timestamps=query_grid
    )
    assert resolved_grid[3000].name == "frame_000001.jpg"

    # 3. gaze_snapshots.py: snapshot at f=3000 (t=1200s) must render the GREEN frame!
    gaze_df = pd.DataFrame(
        [
            {
                "frame_idx": 3000,
                "timestamp_s": 1200.0,
                "track_id": 0,
                "gaze_peak_x": 0.5,
                "gaze_peak_y": 0.5,
                "inout_score": 0.9,
            }
        ]
    )
    heads_df = pd.DataFrame(
        [
            {
                "frame_idx": 3000,
                "timestamp_s": 1200.0,
                "track_id": 0,
                "head_x1": 0.1,
                "head_y1": 0.1,
                "head_x2": 0.25,
                "head_y2": 0.3,
                "head_source": "keypoints",
            }
        ]
    )
    snap_dir = tmp_path / "snaps"
    saved = generate_block_snapshots(
        cam,
        gaze_df,
        heads_df,
        [SessionBlock("storybook", 1190.0, 1210.0, "#FF9800")],
        snap_dir,
        n_samples=1,
        image_width=160,
        image_height=120,
        frame_rate=5.0,
    )
    assert len(saved) == 1
    indiv = list(snap_dir.glob("gaze_storybook_00_*_f3000.jpg"))
    assert len(indiv) == 1
    snap_img = cv2.imread(str(indiv[0]))
    # Bottom-right corner untouched by overlays: GREEN (G >> R), never RED!
    b, g, r = snap_img[110, 150]
    assert int(g) > 200 and int(r) < 50

    # 4. portal/gaze_labels.py: 0-based tracks_2d_smooth.csv must pick exact JPEGs!
    track_rows = []
    for fidx, ts in ((0, 600.0), (1, 600.2), (3000, 1200.0), (3001, 1200.2)):
        for tid, lbl in ((0, "parent"), (1, "child")):
            track_rows.append(
                {
                    "frame_idx": fidx,
                    "timestamp_s": ts,
                    "track_id": tid,
                    "track_label": lbl,
                    "bbox_x1": 10.0,
                    "bbox_y1": 10.0,
                    "bbox_x2": 60.0,
                    "bbox_y2": 100.0,
                    "interpolated": False,
                }
            )
    pd.DataFrame(track_rows).to_csv(cam / "tracks_2d_smooth.csv", index=False)
    label_items = sample_gaze_label_frames(
        cam,
        [
            SessionBlock("grocery", 590.0, 610.0),
            SessionBlock("storybook", 1190.0, 1210.0),
        ],
        frame_rate=5.0,
        n_frames=10,
    )
    by_fidx = {it["frame_idx"]: it["image_name"] for it in label_items}
    assert by_fidx[0] == "frame_000001.jpg"
    assert by_fidx[1] == "frame_000002.jpg"
    assert by_fidx[3000] == "frame_003001.jpg"
    assert by_fidx[3001] == "frame_003002.jpg"

    # 5. gaze_metrics._predict_depth_maps_for_frames: loads RED for f=0, GREEN for f=3000!
    captured: list[np.ndarray] = []

    def _fake_predict(_model, images, **_kw):
        captured.extend(images)
        return [np.full((120, 160), 2.0, dtype=np.float32) for _ in images]

    with (
        patch(
            "gaze_analysis.depth_metric.load_da3_metric_large", return_value=object()
        ),
        patch(
            "gaze_analysis.depth_metric.predict_metric_depth_batch",
            side_effect=_fake_predict,
        ),
        patch("video_inference.device.resolve_device", return_value="cpu"),
    ):
        dmaps = _predict_depth_maps_for_frames(
            cam,
            [0, 3000],
            frame_timestamps={0: 600.0, 3000: 1200.0},
            frame_rate=5.0,
            device="cpu",
        )
    assert set(dmaps.keys()) == {0, 3000}
    assert len(captured) == 2
    # Frame 0 -> RED (BGR R > 200, G < 50); Frame 3000 -> GREEN (G > 200, R < 50)
    assert int(captured[0][60, 80, 2]) > 200 and int(captured[0][60, 80, 1]) < 50
    assert int(captured[1][60, 80, 1]) > 200 and int(captured[1][60, 80, 2]) < 50


# ---------------------------------------------------------------------------
# 2. Storybook joint_attention Priority + Despike + chance_shares Parity
# ---------------------------------------------------------------------------


def _base_frame_row(
    p_pt: tuple[float, float],
    c_pt: tuple[float, float],
    *,
    frame_idx: int = 0,
    timestamp_s: float = 0.0,
    p_in: float = 0.9,
    c_in: float = 0.9,
    p_head: tuple[float, float, float, float] = (100.0, 100.0, 160.0, 160.0),
    c_head: tuple[float, float, float, float] = (300.0, 180.0, 340.0, 220.0),
    p_body: tuple[float, float, float, float] = (80.0, 100.0, 260.0, 480.0),
    c_body: tuple[float, float, float, float] = (220.0, 180.0, 380.0, 460.0),
    **extra: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "frame_idx": frame_idx,
        "timestamp_s": timestamp_s,
        "p_gx": p_pt[0],
        "p_gy": p_pt[1],
        "p_in": p_in,
        "c_gx": c_pt[0],
        "c_gy": c_pt[1],
        "c_in": c_in,
        "p_head": p_head,
        "c_head": c_head,
        "p_body": p_body,
        "c_body": c_body,
    }
    row.update(extra)
    return row


def test_storybook_joint_attention_priority_and_face_still_wins() -> None:
    """Converged non-face gaze inside overlapping body boxes -> joint_attention;
    face-looking still takes priority as mutual_gaze / *_watching."""
    # Book held in overlapping lap area (x=240, y=340) inside BOTH p_body & c_body,
    # well below both faces (p_head y=[100,160], c_head y=[180,220]).
    book_p = (240.0, 340.0)
    book_c = (255.0, 350.0)
    df_book = pd.DataFrame([_base_frame_row(book_p, book_c)])
    assert classify_frames(df_book).tolist() == ["joint_attention"]

    # Book inside ONLY child's body box (p_on=True, c_on=False) -> still joint_attention!
    book_c_lap_p = (340.0, 380.0)
    book_c_lap_c = (355.0, 385.0)
    assert classify_frames(
        pd.DataFrame([_base_frame_row(book_c_lap_p, book_c_lap_c)])
    ).tolist() == ["joint_attention"]

    # Max head-height scaling: p_head_h=60, c_head_h=20 -> 1.5*max=90 (> 75 px),
    # whereas old mean (1.5*40=60) would have missed it!
    df_max_h = pd.DataFrame(
        [
            _base_frame_row(
                (500.0, 400.0),
                (575.0, 400.0),
                p_head=(100.0, 100.0, 160.0, 160.0),  # h=60
                c_head=(300.0, 180.0, 320.0, 200.0),  # h=20
            )
        ]
    )
    assert classify_frames(df_max_h).tolist() == ["joint_attention"]

    # Face-looking STILL wins over joint_attention even when gaze points are close!
    c_face = (320.0, 200.0)
    p_face = (130.0, 130.0)
    # Parent looks at child's face AND child looks right next to own face (close=True)
    assert classify_frames(
        pd.DataFrame([_base_frame_row(c_face, (325.0, 205.0))])
    ).tolist() == ["parent_watching"]
    # Child looks at parent's face AND parent looks right next to own face
    assert classify_frames(
        pd.DataFrame([_base_frame_row((135.0, 135.0), p_face)])
    ).tolist() == ["child_watching"]
    # Mutual face gaze stays mutual_gaze
    assert classify_frames(
        pd.DataFrame([_base_frame_row(c_face, p_face)])
    ).tolist() == ["mutual_gaze"]
    # Non-converged body watching still classifies as both_watching
    assert classify_frames(
        pd.DataFrame([_base_frame_row((350.0, 420.0), (110.0, 420.0))])
    ).tolist() == ["both_watching"]


def test_diffuse_page_teleport_despike_and_blip_absorption() -> None:
    """1-frame diffuse jump (peak < 0.22, jump > 0.35, return < 0.20) -> unknown -> absorbed."""
    w, h = 960, 540
    # 5 consecutive frames of joint attention on book at (0.50, 0.70), except frame 2
    # where parent teleports to (0.05, 0.10) (dist > 0.70 > 0.35) with peak=0.14 < 0.22.
    gaze_rows = []
    head_rows = []
    track_rows = []
    for f in range(5):
        ts = f * 0.2
        px_norm, py_norm, p_peak = (0.05, 0.10, 0.14) if f == 2 else (0.50, 0.70, 0.85)
        gaze_rows.append(
            {
                "frame_idx": f,
                "timestamp_s": ts,
                "track_id": 0,
                "gaze_peak_x": px_norm,
                "gaze_peak_y": py_norm,
                "gaze_peak_value": p_peak,
                "inout_score": 0.95,
            }
        )
        gaze_rows.append(
            {
                "frame_idx": f,
                "timestamp_s": ts,
                "track_id": 1,
                "gaze_peak_x": 0.51,
                "gaze_peak_y": 0.70,
                "gaze_peak_value": 0.85,
                "inout_score": 0.95,
            }
        )
        head_rows.append(
            {
                "frame_idx": f,
                "track_id": 0,
                "head_x1": 0.10,
                "head_y1": 0.15,
                "head_x2": 0.16,
                "head_y2": 0.26,
            }
        )
        head_rows.append(
            {
                "frame_idx": f,
                "track_id": 1,
                "head_x1": 0.75,
                "head_y1": 0.20,
                "head_x2": 0.80,
                "head_y2": 0.30,
            }
        )
        track_rows.append(
            {
                "frame_idx": f,
                "track_id": 0,
                "bbox_x1": 80.0,
                "bbox_y1": 80.0,
                "bbox_x2": 220.0,
                "bbox_y2": 480.0,
            }
        )
        track_rows.append(
            {
                "frame_idx": f,
                "track_id": 1,
                "bbox_x1": 680.0,
                "bbox_y1": 100.0,
                "bbox_x2": 820.0,
                "bbox_y2": 460.0,
            }
        )

    frames = build_frame_table(
        pd.DataFrame(gaze_rows),
        pd.DataFrame(head_rows),
        pd.DataFrame(track_rows),
        image_size=(w, h),
    )
    assert "p_peak" in frames.columns and "c_peak" in frames.columns
    assert frames.attrs["image_size"] == (float(w), float(h))

    raw_cats = classify_frames(frames).tolist()
    assert raw_cats == [
        "joint_attention",
        "joint_attention",
        "unknown",
        "joint_attention",
        "joint_attention",
    ]
    smoothed = gaze_categories(frames, smooth=True)["gaze_category"].tolist()
    assert smoothed == ["joint_attention"] * 5

    # Control: confident glance (peak=0.65 >= 0.22) is NOT despiked!
    frames_conf = frames.copy()
    frames_conf.attrs.update(frames.attrs)
    frames_conf.loc[2, "p_peak"] = 0.65
    assert classify_frames(frames_conf).iloc[2] == "independent"

    # Control: sustained shift (frames 2,3,4 stay at new target -> dist(t-1,t+1) > 0.20)
    frames_shift = frames.copy()
    frames_shift.attrs.update(frames.attrs)
    frames_shift.loc[[2, 3, 4], "p_gx"] = 0.05 * w
    frames_shift.loc[[2, 3, 4], "p_gy"] = 0.10 * h
    assert classify_frames(frames_shift).iloc[2] == "independent"


def test_chance_shares_depth_gate_smooth_parity_and_tracked_duration() -> None:
    """chance_shares honors depth_gate & blip absorption; sparse 39-frame blocks return 0."""
    # Sparse 39-frame block spanning 300 s wall-clock (clustered & uniform):
    # only ~7.6 s of actual tracked data -> MUST NOT emit bogus chance levels!
    ts_clustered = np.concatenate([np.arange(20) * 0.2, 296.4 + np.arange(19) * 0.2])
    assert len(ts_clustered) == 39
    assert chance_shift_rows(pd.DataFrame({"timestamp_s": ts_clustered})) == 0

    ts_uniform_sparse = np.linspace(0.0, 304.0, 39)
    assert chance_shift_rows(pd.DataFrame({"timestamp_s": ts_uniform_sparse})) == 0

    # Real 250-frame (50 s @ 5 fps) block gets valid shift = 125 rows (25 s)
    ts_dense = np.arange(250) * 0.2
    assert chance_shift_rows(pd.DataFrame({"timestamp_s": ts_dense})) == 124 or (
        chance_shift_rows(pd.DataFrame({"timestamp_s": ts_dense})) == 125
    )

    # depth_gate + smooth parity inside chance_shares:
    # Child's gaze lands on parent's face in 2D, EXCEPT depth shows wall (3.8m vs 2.0m).
    rows = []
    for i in range(40):
        rows.append(
            _base_frame_row(
                (500.0, 420.0),  # parent looks at toy
                (130.0, 130.0),  # child 2D gaze hits parent face, but Z=3.8m wall!
                frame_idx=i,
                timestamp_s=i * 0.2,
                p_gaze_z_m=2.0,
                c_z_m=2.0,
                c_gaze_z_m=3.8,
                p_z_m=2.0,
            )
        )
    frames = pd.DataFrame(rows)
    sh_2d = chance_shares(frames, shift_rows=20, depth_gate=False)
    sh_3d = chance_shares(frames, shift_rows=20, depth_gate=True, delta_z_m=0.20)
    assert sh_2d["child_watching_pct"] == 100.0
    assert sh_3d["child_watching_pct"] == 0.0
    assert sh_3d["independent_pct"] == 100.0

    # Blip absorption in shifted chance shares: insert a single-frame child shift blip
    rows_blip = []
    for i in range(20):
        c_pt = (130.0, 130.0) if i == 15 else (600.0, 420.0)
        rows_blip.append(
            _base_frame_row((500.0, 420.0), c_pt, frame_idx=i, timestamp_s=i * 0.2)
        )
    frames_blip = pd.DataFrame(rows_blip)
    sh_raw = chance_shares(frames_blip, shift_rows=10, smooth=False)
    sh_smooth = chance_shares(frames_blip, shift_rows=10, smooth=True)
    assert sh_raw["child_watching_pct"] == pytest.approx(5.0)
    assert sh_smooth["child_watching_pct"] == 0.0


# ---------------------------------------------------------------------------
# 3. Head-Box Min-Size Floor, Pancake Aspect Fix & Monster-Head Cap
# ---------------------------------------------------------------------------


def test_head_bbox_pancake_edge_sliver_and_monster_head_cap() -> None:
    """Enforce >= 16 px floor, h >= 0.75*w aspect, body±15% clip, and <= 0.45*body_h cap."""
    w, h = 960, 540

    def _pose(fidx: int, pts: list[tuple[float, float]]) -> list[dict[str, object]]:
        return [
            {
                "frame_idx": fidx,
                "timestamp_s": fidx * 0.2,
                "track_id": 0,
                "keypoint_name": f"kp_{k:03d}",
                "x_m": x,
                "y_m": y,
                "z_m": 0.0,
                "keypoint_confidence": 0.9,
            }
            for k, (x, y) in enumerate(pts)
        ]

    pose_rows = []
    track_rows = []

    # Frame 0: Flat 5-kp pancake strip (w=40, h=1.6 px) on Cam B
    pose_rows += _pose(
        0, [(400, 200), (410, 200.8), (420, 201.6), (430, 200.4), (440, 200.0)]
    )
    track_rows.append(
        {
            "frame_idx": 0,
            "track_id": 0,
            "bbox_x1": 350.0,
            "bbox_y1": 170.0,
            "bbox_x2": 490.0,
            "bbox_y2": 470.0,
        }
    )

    # Frame 1: Top-left edge sliver (only 2-3 px inside image)
    pose_rows += _pose(1, [(1.0, 1.0), (3.0, 2.0)])
    track_rows.append(
        {
            "frame_idx": 1,
            "track_id": 0,
            "bbox_x1": 0.0,
            "bbox_y1": 0.0,
            "bbox_x2": 80.0,
            "bbox_y2": 200.0,
        }
    )

    # Frame 2: Bottom-right edge sliver
    pose_rows += _pose(2, [(957.0, 537.0), (959.0, 538.0)])
    track_rows.append(
        {
            "frame_idx": 2,
            "track_id": 0,
            "bbox_x1": 880.0,
            "bbox_y1": 350.0,
            "bbox_x2": 960.0,
            "bbox_y2": 540.0,
        }
    )

    # Frame 3: Stray ear keypoint at x=750 while body is [100, 80, 220, 380] (body_h=300)
    # Cap = 0.45 * 300 = 135 px (never a 295x85 monster head!).
    pose_rows += _pose(3, [(150, 100), (160, 95), (170, 100), (750, 100)])
    track_rows.append(
        {
            "frame_idx": 3,
            "track_id": 0,
            "bbox_x1": 100.0,
            "bbox_y1": 80.0,
            "bbox_x2": 220.0,
            "bbox_y2": 380.0,
        }
    )

    # Frame 4: Wide outstretched body [100, 80, 500, 280] (body_h=200, cap=90 px)
    # with stray kp inside wide body at x=460 -> must still cap <= 90 px!
    pose_rows += _pose(4, [(140, 100), (150, 98), (460, 102)])
    track_rows.append(
        {
            "frame_idx": 4,
            "track_id": 0,
            "bbox_x1": 100.0,
            "bbox_y1": 80.0,
            "bbox_x2": 500.0,
            "bbox_y2": 280.0,
        }
    )

    # Frame 5: Completely out-of-frame keypoints (no track) -> must be skipped!
    pose_rows += _pose(5, [(1100.0, 100.0), (1120.0, 105.0)])

    pose_df = pd.DataFrame(pose_rows)
    tracks_df = pd.DataFrame(track_rows)
    out = extract_head_bboxes(pose_df, tracks_df, image_width=w, image_height=h)
    by_f = {int(r.frame_idx): r for r in out.itertuples(index=False)}

    assert set(by_f.keys()) == {0, 1, 2, 3, 4}  # Frame 5 rejected cleanly

    # Frame 0: pancake height >= 0.75 * width and >= 16 px
    r0 = by_f[0]
    w0 = (r0.head_x2 - r0.head_x1) * w
    h0 = (r0.head_y2 - r0.head_y1) * h
    assert w0 >= 16.0 and h0 >= 16.0
    assert h0 >= 0.75 * w0 - 1e-6

    # Frames 1 & 2: edge slivers expanded to >= 16x16 px within [0, 1]
    for fidx in (1, 2):
        rf = by_f[fidx]
        wf = (rf.head_x2 - rf.head_x1) * w
        hf = (rf.head_y2 - rf.head_y1) * h
        assert wf >= 16.0 - 1e-6 and hf >= 16.0 - 1e-6
        assert 0.0 <= rf.head_x1 < rf.head_x2 <= 1.0
        assert 0.0 <= rf.head_y1 < rf.head_y2 <= 1.0

    # Frame 3: stray kp clipped & capped <= 0.45 * 300 = 135 px
    r3 = by_f[3]
    w3 = (r3.head_x2 - r3.head_x1) * w
    h3 = (r3.head_y2 - r3.head_y1) * h
    assert w3 <= 0.45 * 300.0 + 1e-6
    assert h3 <= 0.45 * 300.0 + 1e-6
    assert r3.head_x2 * w < 300.0  # nowhere near stray x=750!

    # Frame 4: wide body monster-head cap <= 0.45 * 200 = 90 px
    r4 = by_f[4]
    w4 = (r4.head_x2 - r4.head_x1) * w
    h4 = (r4.head_y2 - r4.head_y1) * h
    assert w4 <= 0.45 * 200.0 + 1e-6
    assert h4 <= 0.45 * 200.0 + 1e-6

    # Scalar helper matches vectorized path identically
    f3_kps = pose_df[pose_df["frame_idx"] == 3]
    scalar_box = _head_bbox_from_keypoints(
        f3_kps, 0.3, w, h, body_bbox=(100.0, 80.0, 220.0, 380.0)
    )
    assert scalar_box is not None
    assert scalar_box == pytest.approx(
        (r3.head_x1, r3.head_y1, r3.head_x2, r3.head_y2), abs=1e-7
    )


# ---------------------------------------------------------------------------
# 4. uint8 + f16 gaze_heatmaps.npz Roundtrip & Legacy Backward Compat
# ---------------------------------------------------------------------------


def test_gaze_heatmaps_uint8_f16_roundtrip_and_legacy_compat(tmp_path: Path) -> None:
    """uint8+f16 uncompressed NPZ achieves r > 0.9999 and loads legacy f16/f32."""
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[:64, :64]
    maps = []
    keys = []
    for i in range(12):
        cy, cx = rng.uniform(8, 56), rng.uniform(8, 56)
        sigma = rng.uniform(3.0, 9.0)
        scale = float(10.0 ** rng.uniform(-1.0, 0.3))
        hm = (
            scale * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma**2))
            + 0.02 * scale * rng.random((64, 64))
        ).astype(np.float32)
        maps.append(hm)
        keys.append(f"f{i:06d}_t0")
    # Include an all-zero edge-case heatmap
    maps.append(np.zeros((64, 64), dtype=np.float32))
    keys.append("f000099_t0")
    orig = np.stack(maps)

    # Save new format
    new_npz = tmp_path / "gaze_heatmaps.npz"
    save_gaze_heatmaps(new_npz, orig, keys)

    # Verify uncompressed uint8 + float16 scales layout
    with zipfile.ZipFile(new_npz) as zf:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())
    with np.load(new_npz, allow_pickle=False) as raw:
        assert raw["heatmaps"].dtype == np.uint8
        assert "heatmap_scales" in raw.files
        assert raw["heatmap_scales"].dtype == np.float16
        assert raw["heatmap_scales"].shape == (len(orig),)

    loaded, loaded_keys = load_gaze_heatmaps(new_npz)
    assert loaded.dtype == np.float32
    assert loaded_keys == keys
    assert np.all(loaded[-1] == 0.0)
    for i in range(12):
        r = float(np.corrcoef(orig[i].ravel(), loaded[i].ravel())[0, 1])
        assert r > 0.9999
    # Overlap parity
    assert heatmap_overlap(loaded[0], loaded[1]) == pytest.approx(
        heatmap_overlap(orig[0], orig[1]), abs=2e-3
    )

    # Legacy float16 compressed NPZ (no heatmap_scales)
    legacy_f16 = tmp_path / "legacy_f16.npz"
    np.savez_compressed(
        legacy_f16, heatmaps=orig.astype(np.float16), keys=np.array(keys)
    )
    lf16, lk16 = load_gaze_heatmaps(legacy_f16)
    assert lf16.dtype == np.float32
    assert lk16 == keys
    np.testing.assert_allclose(lf16, orig.astype(np.float16).astype(np.float32))

    # Legacy float32 NPZ (no heatmap_scales)
    legacy_f32 = tmp_path / "legacy_f32.npz"
    np.savez(legacy_f32, heatmaps=orig, keys=np.array(keys))
    lf32, lk32 = load_gaze_heatmaps(legacy_f32)
    assert lf32.dtype == np.float32
    assert lk32 == keys
    np.testing.assert_allclose(lf32, orig)


# ---------------------------------------------------------------------------
# 5. DA3 stride=2 Linear Interpolation + Uncompressed save_depth_cache
# ---------------------------------------------------------------------------


def test_da3_stride2_linear_interpolation_and_uncompressed_save(
    tmp_path: Path,
) -> None:
    """Default stride=2 runs keyframes per segment, linearly interpolates gaps,
    never blends across block gaps, and saves uncompressed float16 NPZ."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    # Block 1: frames 0..6 at t=0.0..1.2 (depth = 1.0 + 0.5*f)
    # Block 2 (100 s later): frames 7..11 at t=100.0..100.8 (depth = 10.0 + 0.5*(f-7))
    idx_rows = []
    for f in range(7):
        name = f"frame_{f + 1:06d}.jpg"
        # Encode frame id into pixel value so predictor knows which frame it got
        img = np.full((120, 160, 3), f, dtype=np.uint8)
        cv2.imwrite(str(frames_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
        idx_rows.append({"frame_idx": f, "timestamp_s": f * 0.2, "image_name": name})
    for f in range(7, 12):
        name = f"frame_{f + 1:06d}.jpg"
        img = np.full((120, 160, 3), f, dtype=np.uint8)
        cv2.imwrite(str(frames_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
        idx_rows.append(
            {"frame_idx": f, "timestamp_s": 100.0 + (f - 7) * 0.2, "image_name": name}
        )
    pd.DataFrame(idx_rows).to_csv(frames_dir / "frame_index.csv", index=False)

    predicted_frames: list[int] = []

    def _ramp_predictor(imgs: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for im in imgs:
            f_est = int(round(float(im.mean())))
            predicted_frames.append(f_est)
            z = 1.0 + 0.5 * f_est if f_est < 7 else 10.0 + 0.5 * (f_est - 7)
            out.append(np.full((60, 80), z, dtype=np.float32))
        return out

    # CLI default stride is 2, supports --stride 1
    assert DEFAULT_DA3_STRIDE == 2
    assert depth_arg_parser().parse_args([]).stride == 2
    assert depth_arg_parser().parse_args(["--stride", "1"]).stride == 1

    cache_s2 = tmp_path / "depth_cache_s2.npz"
    build_depth_cache_for_frames(
        frames_dir, cache_s2, batch_size=4, max_width=80, predictor=_ramp_predictor
    )

    # Only keyframes were inferred: [0, 2, 4, 6] + [7, 9, 11] = 7 (not 12!)
    assert predicted_frames == [0, 2, 4, 6, 7, 9, 11]

    # Saved archive is uncompressed (ZIP_STORED)
    with zipfile.ZipFile(cache_s2) as zf:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())

    loaded = load_depth_cache(cache_s2, resize_to_orig=False)
    assert set(loaded.keys()) == set(range(12))
    # Every interpolated frame matches the exact linear ramp with zero cross-block bleed
    for f in range(7):
        expected = 1.0 + 0.5 * f
        assert float(loaded[f].mean()) == pytest.approx(expected, abs=1e-2)
    for f in range(7, 12):
        expected = 10.0 + 0.5 * (f - 7)
        assert float(loaded[f].mean()) == pytest.approx(expected, abs=1e-2)

    # stride=1 runs all 12 frames
    predicted_frames.clear()
    cache_s1 = tmp_path / "depth_cache_s1.npz"
    build_depth_cache_for_frames(
        frames_dir,
        cache_s1,
        batch_size=4,
        max_width=80,
        stride=1,
        predictor=_ramp_predictor,
    )
    assert predicted_frames == list(range(12))

    # save_depth_cache direct call also writes uncompressed NPZ
    direct_npz = tmp_path / "direct_depth.npz"
    save_depth_cache(direct_npz, {0: np.ones((32, 32), dtype=np.float32)})
    with zipfile.ZipFile(direct_npz) as zf:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())


# ---------------------------------------------------------------------------
# 6. Pre-Normalized Heatmap Convergence Parity (synchrony & gaze_metrics)
# ---------------------------------------------------------------------------


def _ref_overlap_float64(a: np.ndarray, b: np.ndarray) -> float:
    out = []
    for hm in (a, b):
        arr = np.asarray(hm, dtype=np.float64)
        h = np.clip(arr - np.median(arr), 0.0, None)
        s = float(h.sum())
        if s <= 0.0:
            return 0.0
        out.append(h / s)
    return float(np.minimum(out[0], out[1]).sum())


def test_prenormalized_heatmap_convergence_parity() -> None:
    """float32 np.partition pre-norm matches float64 reference in synchrony & gaze_metrics."""
    rng = np.random.default_rng(77)
    n_frames = 30
    maps = []
    keys = []
    for f in range(n_frames):
        for tid in (0, 1):
            if f == 5 and tid == 1:
                hm = np.zeros((64, 64), dtype=np.float32)  # zero-mass edge case
            else:
                hm = rng.random((64, 64), dtype=np.float32)
            maps.append(hm)
            keys.append(f"f{f:06d}_t{tid}")
    heatmaps = np.stack(maps)

    # Check prenormalize_heatmaps shape/dtype
    norm_flat, valid = prenormalize_heatmaps(heatmaps)
    assert norm_flat.dtype == np.float32
    assert norm_flat.shape == (2 * n_frames, 64 * 64)
    assert bool(valid[5 * 2 + 1]) is False

    # Reference float64 overlaps
    ref_scores = [
        _ref_overlap_float64(heatmaps[2 * f], heatmaps[2 * f + 1])
        for f in range(n_frames)
    ]

    # synchrony.compute_gaze_convergence parity
    conv_df = compute_gaze_convergence(
        heatmaps, keys, parent_track_id=0, child_track_id=1
    )
    assert list(conv_df["frame_idx"]) == list(range(n_frames))
    np.testing.assert_allclose(
        conv_df["gaze_convergence_score"].to_numpy(), ref_scores, atol=1e-5
    )

    # gaze_metrics._chance_convergence parity
    shift = n_frames // 2
    ref_chance = float(
        np.mean(
            [
                _ref_overlap_float64(
                    heatmaps[2 * f], heatmaps[2 * ((f + shift) % n_frames) + 1]
                )
                for f in range(n_frames)
            ]
        )
    )
    got_chance = _chance_convergence(heatmaps, keys, set(range(n_frames)), 0, 1)
    assert got_chance == pytest.approx(ref_chance, abs=1e-5)

    # gaze_metrics.compute_per_block_gaze_metrics parity (including convergence_df)
    gaze_rows = []
    pose_rows = []
    track_rows = []
    for f in range(n_frames):
        ts = f * 0.2
        for tid, cx in ((0, 200.0), (1, 600.0)):
            gaze_rows.append(
                {
                    "frame_idx": f,
                    "timestamp_s": ts,
                    "track_id": tid,
                    "gaze_peak_x": 0.5,
                    "gaze_peak_y": 0.5,
                    "gaze_peak_value": 0.8,
                    "inout_score": 0.9,
                    "head_source": "keypoints",
                }
            )
            track_rows.append(
                {
                    "frame_idx": f,
                    "timestamp_s": ts,
                    "track_id": tid,
                    "bbox_x1": cx - 40,
                    "bbox_y1": 80.0,
                    "bbox_x2": cx + 40,
                    "bbox_y2": 360.0,
                }
            )
            for k in range(5):
                pose_rows.append(
                    {
                        "frame_idx": f,
                        "timestamp_s": ts,
                        "track_id": tid,
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": cx + (k - 2) * 8.0,
                        "y_m": 120.0 + (k % 2) * 6.0,
                        "z_m": 0.0,
                        "keypoint_confidence": 0.9,
                    }
                )
    res = compute_per_block_gaze_metrics(
        pd.DataFrame(gaze_rows),
        pd.DataFrame(pose_rows),
        pd.DataFrame(track_rows),
        heatmaps,
        keys,
        [SessionBlock("storybook", 0.0, 10.0, "#FF9800")],
        image_width=960,
        image_height=540,
    )
    np.testing.assert_allclose(
        res["convergence_df"]["gaze_convergence_score"].to_numpy(),
        ref_scores,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 7. Pure-CPU Guard: passes with torch / transformers / safetensors blocked
# ---------------------------------------------------------------------------


def test_pr_a_core_paths_run_with_torch_transformers_safetensors_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All pure-CPU PR A paths succeed when heavy GPU deps are blocked."""
    for mod in ("torch", "torchvision", "transformers", "safetensors"):
        monkeypatch.setitem(sys.modules, mod, None)

    # Frame path resolution, uint8+f16 heatmaps, pre-norm convergence, categories
    cam = _build_collision_camera(tmp_path)
    resolved = page_resolve_paths(
        cam, 5.0, pd.DataFrame([{"frame_idx": 3000, "timestamp_s": 1200.0}])
    )
    assert resolved[3000].name == "frame_003001.jpg"

    hms = np.ones((2, 64, 64), dtype=np.float32)
    hms[0, 10:20, 10:20] = 5.0
    hms[1, 10:20, 10:20] = 5.0
    npz_path = tmp_path / "hm.npz"
    save_gaze_heatmaps(npz_path, hms, ["f000000_t0", "f000000_t1"])
    loaded, keys = load_gaze_heatmaps(npz_path)
    conv = compute_gaze_convergence(loaded, keys, 0, 1)
    assert conv["gaze_convergence_score"].iloc[0] == pytest.approx(1.0, abs=1e-3)

    # Depth cache with custom predictor and stride=2
    cache_p = tmp_path / "depth.npz"
    build_depth_cache_for_frames(
        cam / "frames",
        cache_p,
        batch_size=2,
        max_width=80,
        stride=2,
        predictor=lambda imgs: [np.full((60, 80), 2.5, dtype=np.float32) for _ in imgs],
    )
    loaded_depth = load_depth_cache(cache_p, resize_to_orig=False)
    assert set(loaded_depth.keys()) == {0, 1, 3000, 3001}

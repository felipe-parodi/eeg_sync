"""Tests for per-block gaze metrics, frame-level gaze categories, and label evaluation."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import SessionBlock
from gaze_analysis.gaze_categories import (
    CATEGORIES,
    absorb_blips,
    build_frame_table,
    category_shares,
    chance_shares,
    chance_shift_rows,
    classify_frames,
    heatmap_overlap,
    heatmap_overlap_batch,
)
from gaze_analysis.label_eval import (
    calibrate_thresholds,
    heatmap_mass_in_box,
    predicted_target,
    predicted_target_from_heatmap,
    score_gaze_predictions,
)
from tests.factories import make_gaze_df, make_heatmaps, make_pose_df, make_tracks_df
from video_analysis.gaze_metrics import (
    _chance_convergence,
    compute_per_block_gaze_metrics,
    plot_gaze_convergence_per_block,
    save_gaze_outputs,
)
from video_analysis.gaze_metrics import build_arg_parser as gm_parser
from video_analysis.gaze_snapshots import build_arg_parser as gs_parser
from video_analysis.gaze_snapshots import draw_gaze_overlay, generate_block_snapshots

P_HEAD, C_HEAD = (100, 100, 160, 160), (700, 200, 740, 240)
P_BODY, C_BODY = (80, 100, 200, 500), (680, 200, 760, 450)
P_FACE_PT, C_FACE_PT, C_BODY_PT, TOY = (130, 130), (720, 220), (720, 380), (450, 470)

EVAL_BOXES = {"parent": (100, 100, 300, 500), "child": (600, 200, 800, 500)}
EVAL_W, EVAL_H = 1000, 500
_HEAD_TORSO_KPS = tuple(f"kp_{i:03d}" for i in (*range(7), 11, 12))
_HEAD_COLS = "frame_idx track_id head_x1 head_y1 head_x2 head_y2".split()
_GAZE_COLS = (
    "frame_idx timestamp_s track_id gaze_peak_x gaze_peak_y inout_score".split()
)
_LBL_COLS = "frame_idx person target point".split()


def _block_inputs(
    n: int = 50, fps: float = 5.0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, list[str]]:
    rng = np.random.default_rng(0)
    pp = [(float(0.5 + x), float(0.5 + y)) for x, y in rng.normal(0, 0.1, (n, 2))]
    cp = [(float(0.5 + x), float(0.5 + y)) for x, y in rng.normal(0, 0.1, (n, 2))]
    gaze = make_gaze_df(n, pp, cp, fps=fps)
    pose = make_pose_df(
        n_frames=n,
        fps=fps,
        parent_xy=(300.0, 200.0),
        child_xy=(500.0, 200.0),
        keypoints=_HEAD_TORSO_KPS,
        noise_std=2.0,
        use_role_labels=True,
    )
    tracks = make_tracks_df(
        n_frames=n,
        fps=fps,
        tracks=[
            {"track_id": 0, "bbox": (250.0, 100.0, 350.0, 400.0)},
            {"track_id": 1, "bbox": (450.0, 100.0, 550.0, 400.0)},
        ],
    )
    hm_p = [(int(y * 63), int(x * 63)) for x, y in np.clip(pp, 0.05, 0.95)]
    hm_c = [(int(y * 63), int(x * 63)) for x, y in np.clip(cp, 0.05, 0.95)]
    hms, keys = make_heatmaps(n, hm_p, hm_c)
    return gaze, pose, tracks, hms, keys


def _cat_row(
    p_pt: tuple[float, float],
    c_pt: tuple[float, float],
    p_in: float = 0.9,
    c_in: float = 0.9,
    **extra: object,
) -> dict[str, object]:
    return {
        "frame_idx": 0,
        "timestamp_s": 0.0,
        "p_gx": p_pt[0],
        "p_gy": p_pt[1],
        "p_in": p_in,
        "c_gx": c_pt[0],
        "c_gy": c_pt[1],
        "c_in": c_in,
        "p_head": P_HEAD,
        "c_head": C_HEAD,
        "p_body": P_BODY,
        "c_body": C_BODY,
        **extra,
    }


# ---- Per-Block Gaze Metrics & Snapshots ----


def test_compute_gaze_metrics_single_and_multiple_blocks() -> None:
    gaze, pose, tracks, hms, keys = _block_inputs(50)
    res = compute_per_block_gaze_metrics(
        gaze, pose, tracks, hms, keys, [SessionBlock("test", 0.0, 10.0, "#999")]
    )
    assert not res["categories_df"].empty
    assert {"block", "gaze_category"} <= set(res["categories_df"].columns)
    scores = res["convergence_df"]["gaze_convergence_score"]
    assert not scores.empty and (scores >= 0).all() and (scores <= 1).all()
    stats = res["block_stats"][0]
    assert stats["block"] == "test"
    assert {"n_frames", "mutual_gaze_pct", "independent_pct"} <= set(stats)

    blks = [
        SessionBlock("block_a", 0.0, 5.0, "#999"),
        SessionBlock("block_b", 6.0, 10.0, "#999"),
    ]
    multi = compute_per_block_gaze_metrics(gaze, pose, tracks, hms, keys, blks)
    assert {"block_a", "block_b"} <= set(multi["categories_df"]["block"].unique())


def test_compute_gaze_metrics_empty_and_no_heatmaps() -> None:
    gaze10, pose10, trk10, _, _ = _block_inputs(10)
    empty = compute_per_block_gaze_metrics(
        gaze10,
        pose10,
        trk10,
        np.array([]),
        [],
        [SessionBlock("late", 100.0, 200.0, "#999")],
    )
    assert empty["categories_df"].empty and empty["convergence_df"].empty

    gaze50, pose50, trk50, _, _ = _block_inputs(50)
    no_hm = compute_per_block_gaze_metrics(
        gaze50,
        pose50,
        trk50,
        np.array([]),
        [],
        [SessionBlock("test", 0.0, 10.0, "#999")],
    )
    assert not no_hm["categories_df"].empty and no_hm["convergence_df"].empty


def test_gaze_cli_defaults_and_save_outputs(tmp_path: Path) -> None:
    for parser in (gm_parser(), gs_parser()):
        args = parser.parse_args(["--camera-dir", "c", "--session-config", "s.json"])
        assert args.pose_input == "pose_3d_smooth.csv"
        assert args.tracks_input == "tracks_2d_smooth.csv"

    for name in (
        "gaze_categories.png",
        "gaze_categories.svg",
        "gaze_convergence.png",
        "gaze_convergence.svg",
    ):
        (tmp_path / name).write_bytes(b"stale")
    save_gaze_outputs(
        tmp_path,
        {
            "categories_df": pd.DataFrame(),
            "convergence_df": pd.DataFrame(),
            "block_stats": [{"block": "grocery", "convergence_std": float("nan")}],
        },
        [SessionBlock("grocery", 0.0, 10.0, "#999")],
    )
    assert pd.read_csv(tmp_path / "gaze_metrics_categories.csv").empty
    assert pd.read_csv(tmp_path / "gaze_metrics_convergence.csv").empty
    assert not (tmp_path / "gaze_categories.png").exists()
    assert not (tmp_path / "gaze_convergence.svg").exists()
    raw = (tmp_path / "gaze_metrics_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and json.loads(raw)[0]["convergence_std"] is None


def test_gaze_snapshots_custom_ids_nan_guard_and_unreadable_frame(
    tmp_path: Path,
) -> None:
    img = np.zeros((100, 160, 3), dtype=np.uint8)
    heads = pd.DataFrame(
        [(0, 5, 0.1, 0.1, 0.3, 0.3), (0, 9, float("nan"), 0.1, 0.6, 0.3)],
        columns=_HEAD_COLS,
    )
    gaze = pd.DataFrame([(0, 0.0, 5, 0.5, 0.5, 0.9)], columns=_GAZE_COLS)
    out = draw_gaze_overlay(img, gaze, heads, 160, 100, parent_id=5, child_id=9)
    assert (out[:, :, 2] == 255).any()

    fdir = tmp_path / "frames"
    fdir.mkdir()
    cv2.imwrite(str(fdir / "frame_000001.jpg"), img)
    (fdir / "frame_000002.jpg").write_bytes(b"corrupt")
    cv2.imwrite(str(fdir / "frame_000003.jpg"), img)
    pd.DataFrame(
        [
            (0, 0.0, "frame_000001.jpg"),
            (50, 10.0, "frame_000002.jpg"),
            (100, 20.0, "frame_000003.jpg"),
        ],
        columns=["frame_idx", "timestamp_s", "image_name"],
    ).to_csv(fdir / "frame_index.csv", index=False)
    gaze_df = pd.DataFrame(
        [(fi, ts, 0, 0.5, 0.5, 0.9) for fi, ts in ((0, 0.0), (50, 10.0), (100, 20.0))],
        columns=_GAZE_COLS,
    )
    head_df = pd.DataFrame(
        [(fi, 0, 0.1, 0.1, 0.2, 0.2) for fi in (0, 50, 100)], columns=_HEAD_COLS
    )
    out_dir = tmp_path / "snaps"
    generate_block_snapshots(
        tmp_path,
        gaze_df,
        head_df,
        [SessionBlock("play", 0.0, 30.0)],
        out_dir,
        n_samples=3,
        frame_rate=5.0,
    )
    saved = sorted(p.name for p in out_dir.glob("gaze_play_*.jpg"))
    assert (
        len(saved) == 2
        and saved[0].endswith("_0m00s_f0.jpg")
        and saved[1].endswith("_0m20s_f100.jpg")
    )


def test_gaze_convergence_figure_label_and_multishift_chance(tmp_path: Path) -> None:
    hms, keys = make_heatmaps(200, [(32, 32)] * 200, [(20, 40)] * 200)
    ch = _chance_convergence(hms, keys, set(range(200)), 0, 1, shift_rows=60)
    assert ch is not None and 0.0 <= ch <= 1.0

    conv = pd.DataFrame(
        {
            "frame_idx": range(20),
            "timestamp_s": np.arange(20) * 0.2,
            "gaze_convergence_score": np.linspace(0.2, 0.8, 20),
            "block": ["grocery"] * 20,
        }
    )
    plot_gaze_convergence_per_block(
        conv, [SessionBlock("grocery", 0.0, 5.0)], tmp_path / "conv"
    )
    svg = (tmp_path / "conv.svg").read_text(encoding="utf-8").lower()
    assert "cosine similarity" not in svg and "heatmap overlap" in svg


# ---- Frame-Level Gaze Categories & Heatmap Overlap ----


@pytest.mark.parametrize(
    "p_pt, c_pt, p_in, c_in, expected",
    [
        (C_FACE_PT, P_FACE_PT, 0.9, 0.9, "mutual_gaze"),
        (C_FACE_PT, TOY, 0.9, 0.9, "parent_watching"),
        (C_BODY_PT, TOY, 0.9, 0.9, "parent_watching"),
        (TOY, P_FACE_PT, 0.9, 0.9, "child_watching"),
        (C_BODY_PT, (140, 300), 0.9, 0.9, "both_watching"),
        (TOY, (TOY[0] + 30, TOY[1]), 0.9, 0.9, "joint_attention"),
        (TOY, (450, 60), 0.9, 0.9, "independent"),
        (TOY, TOY, 0.2, 0.9, "unknown"),
        (TOY, P_FACE_PT, 0.2, 0.9, "child_watching"),
    ],
)
def test_classify_frames(
    p_pt: tuple[float, float],
    c_pt: tuple[float, float],
    p_in: float,
    c_in: float,
    expected: str,
) -> None:
    assert classify_frames(
        pd.DataFrame([_cat_row(p_pt, c_pt, p_in, c_in)])
    ).tolist() == [expected]


def test_classify_frames_head_scale_missing_and_nan_guards() -> None:
    assert classify_frames(
        pd.DataFrame([_cat_row(TOY, (TOY[0] + 70, TOY[1]))])
    ).tolist() == ["joint_attention"]
    small = _cat_row(
        TOY,
        (TOY[0] + 70, TOY[1]),
        p_head=(100, 100, 115, 115),
        c_head=(700, 200, 715, 215),
    )
    assert classify_frames(pd.DataFrame([small])).tolist() == ["independent"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = classify_frames(
            pd.DataFrame(
                [
                    _cat_row(TOY, TOY, c_body=None, c_head=None),
                    _cat_row((float("nan"), 100.0), TOY),
                    _cat_row(TOY, (450, 60), p_head=None, c_head=None),
                ]
            )
        ).tolist()
    assert got == ["unknown", "unknown", "unknown"]
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)


def test_absorb_blips_consecutive_gap_and_time_symmetry() -> None:
    cats = pd.Series(["a", "a", "b", "a", "a", "c", "a"])
    assert absorb_blips(cats, pd.Series([0, 1, 2, 3, 4, 5, 9])).tolist() == list(
        "aaaaaca"
    )
    sub = pd.Series(["a", "b", "a", "b", "c"])
    idx, ts = pd.Series([0, 2, 4, 6, 8]), pd.Series([0.0, 0.4, 0.8, 1.2, 1.6])
    fwd = absorb_blips(sub, idx, ts).tolist()
    rev = absorb_blips(sub[::-1].reset_index(drop=True), idx, ts).tolist()[::-1]
    assert fwd == list("aabbc") and fwd == rev


def test_category_shares_and_chance_levels() -> None:
    shares = category_shares(
        pd.Series(["mutual_gaze", "unknown", "unknown", "independent"])
    )
    assert set(shares) == {f"{c}_pct" for c in CATEGORIES}
    assert shares["unknown_pct"] == 50.0 and sum(shares.values()) == pytest.approx(
        100.0
    )
    assert (
        chance_shift_rows(pd.DataFrame({"timestamp_s": [i * 0.2 for i in range(11)]}))
        == 0
    )
    assert (
        chance_shift_rows(pd.DataFrame({"timestamp_s": [i * 0.2 for i in range(1000)]}))
        == 300
    )

    pair = pd.DataFrame(
        [
            _cat_row(
                C_FACE_PT if i < 10 else TOY,
                P_FACE_PT if i < 10 else (450, 60),
                frame_idx=i,
                timestamp_s=i / 6,
            )
            for i in range(20)
        ]
    )
    assert category_shares(classify_frames(pair))["mutual_gaze_pct"] == 50.0
    assert chance_shares(pair, shift_rows=10)["mutual_gaze_pct"] == 0.0

    left = ((100, 200, 140, 240), (80, 200, 160, 450), (120, 220))
    right = ((700, 200, 740, 240), (680, 200, 760, 450), (720, 220))
    moving = pd.DataFrame(
        [
            _cat_row(
                (left if i < 250 else right)[2],
                TOY,
                frame_idx=i,
                timestamp_s=i * 0.2,
                c_head=(left if i < 250 else right)[0],
                c_body=(left if i < 250 else right)[1],
            )
            for i in range(500)
        ]
    )
    assert category_shares(classify_frames(moving))["parent_watching_pct"] == 100.0
    assert chance_shares(moving, shift_rows=100)["parent_watching_pct"] < 65.0


def test_build_frame_table_and_heatmap_overlap() -> None:
    gaze = pd.DataFrame(
        [(5, 1.0, 0, 0.75, 0.4, 0.9), (5, 1.0, 1, 0.135, 0.24, 0.8)], columns=_GAZE_COLS
    )
    heads = pd.DataFrame(
        [
            (5, 0, 100 / 960, 100 / 540, 160 / 960, 160 / 540),
            (5, 1, 700 / 960, 200 / 540, 740 / 960, 240 / 540),
        ],
        columns=_HEAD_COLS,
    )
    tracks = make_tracks_df(
        timestamps=[1.0],
        frame_indices=[5],
        tracks=[{"track_id": 0, "bbox": P_BODY}, {"track_id": 1, "bbox": C_BODY}],
    )
    frames = build_frame_table(gaze, heads, tracks, image_size=(960, 540))
    assert len(frames) == 1
    row = frames.iloc[0]
    assert row["p_gx"] == pytest.approx(720.0) and row["c_in"] == pytest.approx(0.8)
    assert tuple(row["c_head"]) == pytest.approx(C_HEAD)
    assert classify_frames(frames).tolist() == ["mutual_gaze"]

    bad = np.ones((64, 64), dtype=np.float32)
    bad[0, 0] = np.nan
    assert (
        heatmap_overlap(
            bad, np.random.default_rng(0).random((64, 64)).astype(np.float32)
        )
        == 0.0
    )
    a = np.random.default_rng(1).random((5, 64, 64)).astype(np.float32)
    b = np.random.default_rng(2).random((5, 64, 64)).astype(np.float32)
    scalar = np.array([heatmap_overlap(a[i], b[i]) for i in range(5)])
    np.testing.assert_allclose(heatmap_overlap_batch(a, b), scalar, atol=1e-5)
    np.testing.assert_allclose(
        heatmap_overlap_batch(a.astype(np.float16), b.astype(np.float16)),
        scalar,
        atol=2e-3,
    )


# ---- Gaze Label Evaluation & Calibration ----


@pytest.mark.parametrize(
    "point, inout, head, expected",
    [
        ((0.70, 0.45), 0.9, None, "partner_face"),
        ((0.70, 0.90), 0.9, None, "partner_body"),
        ((0.45, 0.20), 0.9, None, "not_partner"),
        ((0.70, 0.45), 0.1, None, "not_partner"),
        ((0.70, 0.45), float("nan"), None, "not_partner"),
        ((float("nan"), 0.45), 0.9, None, "not_partner"),
        ((0.70, 0.38), 0.9, (650.0, 200.0, 750.0, 260.0), "partner_face"),
        ((0.70, 0.80), 0.9, (650.0, 200.0, 750.0, 260.0), "partner_body"),
    ],
)
def test_predicted_target(
    point: tuple[float, float],
    inout: float,
    head: tuple[float, float, float, float] | None,
    expected: str,
) -> None:
    assert (
        predicted_target(
            point,
            EVAL_BOXES["child"],
            EVAL_W,
            EVAL_H,
            inout=inout,
            partner_head_box=head,
        )
        == expected
    )


def _eval_tracks(p_id: int, c_id: int) -> pd.DataFrame:
    return make_tracks_df(
        timestamps=[0.2],
        frame_indices=[1],
        tracks=[
            {"track_id": p_id, "bbox": EVAL_BOXES["parent"]},
            {"track_id": c_id, "bbox": EVAL_BOXES["child"]},
        ],
    )


def test_score_gaze_predictions_and_calibration() -> None:
    labels = pd.DataFrame(
        [
            (1, "parent", "partner_face", [0.7, 0.45]),
            (1, "child", "object", None),
            (2, "child", "cant_tell", None),
        ],
        columns=_LBL_COLS,
    )
    gaze = pd.DataFrame(
        [(1, 0.2, 0, 0.72, 0.45, 0.9), (1, 0.2, 1, 0.20, 0.30, 0.9)], columns=_GAZE_COLS
    )
    sc = score_gaze_predictions(labels, gaze, _eval_tracks(0, 1), (EVAL_W, EVAL_H))
    assert sc["n_labels"] == 2 and sc["target_accuracy"] == 0.5
    assert sc["looking_at_partner_accuracy"] == 0.5 and sc["n_points"] == 1
    assert sc["point_error_median"] == pytest.approx(0.02, abs=1e-6)

    lbl2 = pd.DataFrame(
        [(1, "parent", "partner_face", [0.7, 0.45]), (1, "child", "elsewhere", None)],
        columns=_LBL_COLS,
    )
    gaze2 = pd.DataFrame(
        [(1, 0.2, 5, 0.70, 0.45, 0.9), (1, 0.2, 9, 0.20, 0.30, 0.4)], columns=_GAZE_COLS
    )
    trk2 = _eval_tracks(5, 9)
    sc2 = score_gaze_predictions(
        lbl2, gaze2, trk2, (EVAL_W, EVAL_H), parent_id=5, child_id=9
    )
    assert sc2["n_labels"] == 2 and sc2["target_accuracy"] == 1.0

    hm = np.zeros((64, 64), dtype=np.float32)
    hm[26:34, 42:48] = 1.0
    assert heatmap_mass_in_box(hm, (600, 200, 800, 290), (EVAL_W, EVAL_H)) > 0.5
    got = predicted_target_from_heatmap(
        hm, EVAL_BOXES["child"], (EVAL_W, EVAL_H), inout=0.9, mass_threshold=0.2
    )
    assert got == "partner_face"

    cal = calibrate_thresholds(
        lbl2,
        gaze2,
        trk2,
        (EVAL_W, EVAL_H),
        parent_id=5,
        child_id=9,
        inout_grid=(0.3, 0.5, 0.7),
        face_scale_grid=(1.5,),
    )
    assert cal["best_scores"]["target_accuracy"] == 1.0
    assert cal["best_params"]["inout_threshold"] in (0.5, 0.7)

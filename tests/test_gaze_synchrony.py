"""Tests for gaze_analysis.synchrony — parent-child synchrony metrics."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from gaze_analysis.synchrony import (
    _chance_shifts,
    compute_gaze_categories,
    compute_gaze_convergence,
    compute_movement_sync,
    compute_movement_xcorr,
    compute_movement_xcorr_chance,
    compute_torso_proximity,
)
from tests.factories import make_body_pose, make_gaze_df, make_heatmaps, make_pose_df

W, H = 960, 540
_HEAD_COLS = ["frame_idx", "track_id", "head_x1", "head_y1", "head_x2", "head_y2"]
_TRK_COLS = ["frame_idx", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]


def _pose_at(ts: np.ndarray, px: np.ndarray, cx: np.ndarray) -> pd.DataFrame:
    return make_pose_df(
        [(float(x), 200.0) for x in px],
        [(float(x), 200.0) for x in cx],
        timestamps=ts,
    )


def _two_runs_with_gap(fps: float = 6.0) -> tuple[np.ndarray, float, float]:
    first, second = np.arange(0, 30, 1 / fps), np.arange(90, 120, 1 / fps)
    return np.concatenate([first, second]), float(first[-1]), float(second[0])


def _walk(n: int, seed: int, scale: float = 4.0) -> np.ndarray:
    return np.cumsum(np.random.default_rng(seed).normal(0, scale, n))


def _ts(dur: float, dt: float = 0.2) -> np.ndarray:
    return np.round(np.arange(0, dur, dt), 6)


def _categories(
    p_gaze: list[tuple[float, float]],
    c_gaze: list[tuple[float, float]],
    p_head: tuple[float, float],
    c_head: tuple[float, float],
    n: int = 3,
    missing_c_head: tuple[int, ...] = (),
) -> pd.DataFrame:
    gaze = make_gaze_df(n, p_gaze, c_gaze)
    heads = pd.DataFrame(
        [
            (f, t, hx - 0.03, hy - 0.05, hx + 0.03, hy + 0.05)
            for f in range(n)
            for t, (hx, hy) in ((0, p_head), (1, c_head))
            if not (t == 1 and f in missing_c_head)
        ],
        columns=_HEAD_COLS,
    )
    tracks = pd.DataFrame(
        [
            (f, t, (hx - 0.06) * W, (hy - 0.06) * H, (hx + 0.06) * W, (hy + 0.5) * H)
            for f in range(n)
            for t, (hx, hy) in ((0, p_head), (1, c_head))
        ],
        columns=_TRK_COLS,
    )
    return compute_gaze_categories(gaze, heads, tracks, (W, H), 0, 1)


# ---- Metric 1: Torso Proximity ----


@pytest.mark.parametrize(
    "parent_xy, child_xy, n, expected",
    [
        ((100.0, 200.0), (200.0, 200.0), 5, 100.0),
        ((200.0, 200.0), (200.0, 200.0), 3, 0.0),
        ((0.0, 0.0), (300.0, 400.0), 3, 500.0),
    ],
)
def test_torso_proximity_distances(
    parent_xy: tuple[float, float],
    child_xy: tuple[float, float],
    n: int,
    expected: float,
) -> None:
    pose = make_pose_df([parent_xy] * n, [child_xy] * n)
    res = compute_torso_proximity(pose, parent_track_id=0, child_track_id=1)
    assert len(res) == n
    np.testing.assert_allclose(res["torso_distance_px"].values, expected, atol=0.5)


def test_torso_proximity_ignores_low_confidence_sentinel_keypoints() -> None:
    """Low-confidence (0, 0) shoulder/hip sentinels must not pull torso centroids."""
    pose = make_pose_df([(200.0, 200.0)] * 3, [(300.0, 200.0)] * 3)
    bad = (pose["track_id"] == 0) & (pose["keypoint_name"] == "kp_012")
    pose.loc[bad, ["x_m", "y_m", "keypoint_confidence"]] = [0.0, 0.0, 0.05]
    res = compute_torso_proximity(pose, 0, 1)
    np.testing.assert_allclose(res["torso_distance_px"].values, 100.0, atol=5.0)


# ---- Metric 2: Cross-Correlation of Movement & Chance Baseline ----


def test_xcorr_identical_signals() -> None:
    pts = [(float(100 + 20 * np.sin(np.pi * t)), 200.0) for t in np.arange(50) / 5.0]
    res = compute_movement_xcorr(make_pose_df(pts, pts), 0, 1, 10.0, 2.0)
    assert res["peak_xcorr"].max() > 0.9
    assert abs(res.loc[res["peak_xcorr"].idxmax(), "peak_lag_s"]) < 0.5


def test_xcorr_shifted_signals() -> None:
    fps, delay = 5.0, 5
    sig = 20.0 * np.sin(2 * np.pi * 0.3 * (np.arange(75) / fps))
    cx = 200.0 + np.roll(sig, delay)
    cx[:delay] = 200.0
    pose = make_pose_df(
        [(float(200 + x), 200.0) for x in sig],
        [(float(x), 200.0) for x in cx],
        fps=fps,
    )
    res = compute_movement_xcorr(pose, 0, 1, window_s=10.0, max_lag_s=2.0)
    valid = res[res["peak_xcorr"] > 0.5]
    if len(valid) > 0:
        assert valid["peak_lag_s"].median() > 0.0


def test_xcorr_uncorrelated_signals() -> None:
    rng = np.random.default_rng(42)
    p = [(float(x), 200.0) for x in rng.normal(200.0, 20.0, 50)]
    c = [(float(x), 200.0) for x in rng.normal(200.0, 20.0, 50)]
    res = compute_movement_xcorr(make_pose_df(p, c), 0, 1, 10.0, 2.0)
    assert res["peak_xcorr"].mean() < 0.7


def test_xcorr_windows_respect_gaps_and_report_segment_ids() -> None:
    ts, g0, g1 = _two_runs_with_gap()
    sig = 200.0 + _walk(len(ts), 0, scale=3.0)
    res = compute_movement_xcorr(_pose_at(ts, sig, sig + 50.0), 0, 1, 5.0, 2.0)
    assert not res.empty
    assert not ((res["window_start_s"] <= g0) & (res["window_end_s"] >= g1)).any()
    assert ((res["window_end_s"] - res["window_start_s"]) <= 5.0 + 1 / 6 + 1e-9).all()
    before = res[res["window_end_s"] <= g0]["segment_id"].unique()
    after = res[res["window_start_s"] > g0]["segment_id"].unique()
    assert len(before) == 1 and len(after) == 1 and before[0] != after[0]


def test_xcorr_short_run_jump_across_gap_and_max_lag() -> None:
    ts_short = np.arange(0, 3, 1 / 6.0)
    x = 200.0 + 10.0 * np.sin(ts_short)
    empty = compute_movement_xcorr(_pose_at(ts_short, x, x), 0, 1, 5.0, 2.0)
    assert empty.empty
    assert {"window_start_s", "window_end_s", "peak_xcorr", "peak_lag_s"} <= set(
        empty.columns
    )

    ts_gap, g0, _ = _two_runs_with_gap()
    jump = compute_movement_xcorr(
        _pose_at(
            ts_gap,
            np.where(ts_gap <= g0, 100.0, 600.0),
            np.where(ts_gap <= g0, 150.0, 700.0),
        ),
        0,
        1,
        5.0,
        2.0,
    )
    assert not jump.empty and (jump["peak_xcorr"] == 0.0).all()

    ts_lag = np.arange(0, 60, 1 / 6.0)
    parent = 200.0 + _walk(len(ts_lag), 3, scale=3.0)
    lagged = compute_movement_xcorr(
        _pose_at(ts_lag, parent, np.roll(parent, 2)), 0, 1, 5.0, 0.3
    )
    assert not lagged.empty and (lagged["peak_lag_s"].abs() <= 0.3 + 1e-9).all()


def test_xcorr_chance_shared_independent_and_short_block() -> None:
    ts = np.arange(0, 180, 1 / 6.0)
    p = 200.0 + _walk(len(ts), 5, scale=3.0)
    shared = _pose_at(ts, p, p + 40.0)
    r_sh = compute_movement_xcorr(shared, 0, 1, 5.0, 2.0)["peak_xcorr"].mean()
    c_sh = compute_movement_xcorr_chance(shared, 0, 1, 5.0, 2.0)["peak_xcorr"].mean()
    assert r_sh - c_sh > 0.3

    ts_l = np.arange(0, 600, 1 / 6.0)
    ind = _pose_at(
        ts_l,
        200.0 + _walk(len(ts_l), 6, scale=3.0),
        400.0 + _walk(len(ts_l), 60, scale=3.0),
    )
    r_in = compute_movement_xcorr(ind, 0, 1, 5.0, 2.0)["peak_xcorr"].mean()
    c_in = compute_movement_xcorr_chance(ind, 0, 1, 5.0, 2.0)["peak_xcorr"].mean()
    assert abs(r_in - c_in) < 0.05

    ts_s = np.arange(0, 40, 1 / 6.0)
    ps = 200.0 + _walk(len(ts_s), 7, scale=3.0)
    ch_s = compute_movement_xcorr_chance(_pose_at(ts_s, ps, ps), 0, 1, 5.0, 2.0)
    assert not ch_s.empty and ch_s["peak_xcorr"].mean() < 0.9


# ---- Metric 3: Gaze Categories ----


@pytest.mark.parametrize(
    "p_gaze, c_gaze, p_head, c_head, expected",
    [
        ((0.7, 0.3), (0.2, 0.3), (0.2, 0.3), (0.7, 0.3), "mutual_gaze"),
        ((0.5, 0.9), (0.5, 0.9), (0.2, 0.3), (0.8, 0.3), "joint_attention"),
        ((0.45, 0.05), (0.5, 0.95), (0.2, 0.3), (0.8, 0.3), "independent"),
        ((0.8, 0.3), (0.8, 0.31), (0.2, 0.3), (0.8, 0.3), "parent_watching"),
    ],
)
def test_gaze_categories_basic_cases(
    p_gaze: tuple[float, float],
    c_gaze: tuple[float, float],
    p_head: tuple[float, float],
    c_head: tuple[float, float],
    expected: str,
) -> None:
    res = _categories([p_gaze] * 3, [c_gaze] * 3, p_head, c_head)
    assert all(res["gaze_category"] == expected)


def test_missing_head_box_aligns_by_frame_idx() -> None:
    res = _categories(
        [(0.7, 0.3)] * 5,
        [(0.2, 0.3)] * 5,
        (0.2, 0.3),
        (0.7, 0.3),
        n=5,
        missing_c_head=(2, 3),
    )
    by_f = dict(zip(res["frame_idx"], res["gaze_category"]))
    assert by_f[0] == by_f[1] == by_f[4] == "mutual_gaze"
    assert by_f[2] == by_f[3] == "both_watching"


# ---- Metric 4: Gaze Convergence Score ----


@pytest.mark.parametrize(
    "p_peak, c_peak, lo, hi",
    [
        ((32, 32), (32, 32), 0.99, 1.01),
        ((5, 5), (58, 58), -0.01, 0.1),
        ((32, 25), (32, 39), 0.1, 0.95),
    ],
)
def test_gaze_convergence_overlap_regimes(
    p_peak: tuple[int, int], c_peak: tuple[int, int], lo: float, hi: float
) -> None:
    hms, keys = make_heatmaps(3, [p_peak] * 3, [c_peak] * 3)
    res = compute_gaze_convergence(hms, keys, parent_track_id=0, child_track_id=1)
    assert len(res) == 3 and lo < float(res["gaze_convergence_score"].mean()) < hi


def test_gaze_convergence_inout_gating_float16_and_empty_schema() -> None:
    hms, keys = make_heatmaps(3, [(32, 32)] * 3, [(32, 32)] * 3)
    gaze = make_gaze_df(3, [(0.5, 0.5)] * 3, [(0.5, 0.5)] * 3)
    gaze.loc[(gaze["frame_idx"] == 1) & (gaze["track_id"] == 1), "inout_score"] = 0.2
    gaze.loc[(gaze["frame_idx"] == 2) & (gaze["track_id"] == 0), "inout_score"] = np.nan

    res = compute_gaze_convergence(hms.astype(np.float16), keys, 0, 1, gaze_df=gaze)
    assert list(res["frame_idx"]) == [0]
    assert res["gaze_convergence_score"].iloc[0] > 0.99

    empty = compute_gaze_convergence(hms, [], 0, 1)
    assert empty.empty and list(empty.columns) == [
        "frame_idx",
        "gaze_convergence_score",
    ]


# ---- Metric 5: Whole-body Movement Synchrony ----


def test_body_sync_shared_and_independent_movement() -> None:
    ts = _ts(240)
    w = _walk(len(ts), 1)
    real, chance = compute_movement_sync(make_body_pose(ts, w, w), 0, 1)
    assert real["sync_r"].mean() > 0.9
    assert real["sync_r"].mean() - chance["sync_r"].mean() > 0.5

    ts_i = _ts(600)
    ri, ci = compute_movement_sync(
        make_body_pose(ts_i, _walk(len(ts_i), 2), _walk(len(ts_i), 3)), 0, 1
    )
    assert abs(ri["sync_r"].mean()) < 0.1
    assert abs(ri["sync_r"].mean() - ci["sync_r"].mean()) < 0.1


def test_body_sync_ignores_low_conf_keypoints_and_brief_outliers() -> None:
    ts = _ts(120)
    w = _walk(len(ts), 4)
    base = make_body_pose(ts, w, w)
    low_kp = (base["track_id"] == 0) & (base["keypoint_name"] == "kp_016")
    base.loc[low_kp, "keypoint_confidence"] = 0.1
    clean, _ = compute_movement_sync(base, 0, 1)

    noisy = base.copy()
    noisy.loc[low_kp, "x_m"] += np.random.default_rng(11).normal(0, 500, low_kp.sum())
    np.testing.assert_allclose(
        clean["sync_r"], compute_movement_sync(noisy, 0, 1)[0]["sync_r"], atol=1e-9
    )

    glitch = base.copy()
    hit = (
        (glitch["track_id"] == 0)
        & (glitch["keypoint_name"] == "kp_003")
        & np.isclose(glitch["timestamp_s"], ts[100])
    )
    glitch.loc[hit, "x_m"] += 1000.0
    glitch.loc[hit, "keypoint_confidence"] = 0.1
    np.testing.assert_allclose(
        clean["sync_r"], compute_movement_sync(glitch, 0, 1)[0]["sync_r"], atol=1e-9
    )


def test_body_sync_windows_and_chance_shifts() -> None:
    ts_gap = np.round(
        np.concatenate([np.arange(0, 50, 0.2), np.arange(110, 125, 0.2)]), 6
    )
    wg = _walk(len(ts_gap), 5)
    real, _ = compute_movement_sync(make_body_pose(ts_gap, wg, wg), 0, 1)
    assert ((real["window_end_s"] - real["window_start_s"]) <= 20.0 + 1e-6).all()
    assert (real["window_end_s"] < 50).all()
    assert {"segment_id", "window_start_s", "window_end_s", "sync_r"} <= set(
        real.columns
    )

    ts300 = _ts(300)
    w300 = _walk(len(ts300), 6)
    shifts = sorted(
        compute_movement_sync(make_body_pose(ts300, w300, w300), 0, 1)[1][
            "shift_s"
        ].unique()
    )
    assert len(shifts) == 10 and shifts[0] == 20.0 and shifts[-1] == 280.0

    ts90 = _ts(90)
    w90 = _walk(len(ts90), 7)
    s90 = sorted(
        compute_movement_sync(make_body_pose(ts90, w90, w90), 0, 1)[1][
            "shift_s"
        ].unique()
    )
    assert s90 == [20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    assert _chance_shifts(1000, 0.2, 10.0, max_shifts=2) == []
    assert len(_chance_shifts(1000, 0.2, 10.0, max_shifts=3)) == 3


@pytest.mark.parametrize("dur, win, seed", [(50, 20.0, 12), (30, 10.0, 9)])
def test_body_sync_no_chance_level_for_short_data(
    dur: int, win: float, seed: int
) -> None:
    ts = _ts(dur)
    w = _walk(len(ts), seed)
    real, chance = compute_movement_sync(make_body_pose(ts, w, w), 0, 1, window_s=win)
    assert not real.empty and chance.empty


def test_body_sync_flat_and_untracked_child_give_empty_without_warnings() -> None:
    ts = _ts(120)
    assert compute_movement_sync(
        make_body_pose(ts, _walk(len(ts), 13), np.zeros(len(ts))), 0, 1
    )[0].empty

    w = _walk(len(ts), 14)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        real_u, _ = compute_movement_sync(
            make_body_pose(ts, w, w, child_conf=0.1), 0, 1
        )
    assert real_u.empty
    assert not any(issubclass(w_.category, RuntimeWarning) for w_ in caught)


def test_body_sync_chance_matches_real_windows_and_drops_incomplete_shifts() -> None:
    ts = _ts(200)
    c1 = _walk(len(ts), 15)
    c1[200:400] = c1[200]
    real, chance = compute_movement_sync(
        make_body_pose(ts, _walk(len(ts), 16), c1), 0, 1
    )
    real_keys = set(zip(real["segment_id"], real["window_start_s"]))
    for _, tbl in chance.groupby("shift_s"):
        assert set(zip(tbl["segment_id"], tbl["window_start_s"])) == real_keys

    c2 = _walk(len(ts), 17)
    c2[500:650] = c2[500]
    real2, chance2 = compute_movement_sync(
        make_body_pose(ts, _walk(len(ts), 18), c2), 0, 1
    )
    assert (chance2.groupby("shift_s").size() == len(real2)).all()

"""Tests for temporal interpolation, confidence-gated infill, and EMA smoothing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.factories import make_camera_dir, make_tracks_df
from video_analysis import interpolate as ip
from video_analysis import temporal_smooth as ts
from video_analysis.interpolate import InterpolationConfig
from video_analysis.temporal_smooth import SmoothingConfig

# tau giving effective_alpha == 0.5 at dt == 1.0 s: alpha = 1 - exp(-1 / tau)
_TAU_HALF = -1.0 / np.log(0.5)
_POSE_COLS = (
    "frame_idx timestamp_s track_id track_label keypoint_name "
    "x_m y_m z_m keypoint_confidence"
).split()


def _tser(
    times: list[float],
    x1s: list[float],
    *,
    tid: int = 0,
    lbl: str = "parent",
    fps: float = 5.0,
    fidx: list[int] | None = None,
    confs: list[float] | None = None,
) -> pd.DataFrame:
    fi = fidx if fidx is not None else [int(round(t * fps)) for t in times]
    tr = [{"track_id": tid, "track_label": lbl}]
    df = make_tracks_df(timestamps=times, frame_indices=fi, tracks=tr).rename(
        columns={"bbox_confidence": "track_confidence"}
    )
    df["bbox_x1"], df["bbox_y1"], df["bbox_x2"], df["bbox_y2"] = x1s, 10.0, 100.0, 200.0
    if confs is not None:
        df["track_confidence"] = confs
    return df


def _pser(
    xs: list[float] | None = None,
    *,
    ys: list[float] | None = None,
    zs: list[float] | None = None,
    cs: list[float] | None = None,
    ts: list[float] | None = None,
    tid: int = 0,
    lbl: str = "parent",
    kp: str = "kp_000",
) -> pd.DataFrame:
    n = len(xs) if xs is not None else 5
    rng = [float(i) for i in range(n)]
    return pd.DataFrame(
        {
            "frame_idx": list(range(n)),
            "timestamp_s": ts if ts is not None else rng,
            "track_id": tid,
            "track_label": lbl,
            "keypoint_name": kp,
            "x_m": xs if xs is not None else rng,
            "y_m": ys if ys is not None else rng,
            "z_m": zs if zs is not None else [0.0] * n,
            "keypoint_confidence": cs if cs is not None else [0.9] * n,
        }
    )


# --- Interpolation ---


def test_interpolate_camera_outputs_generates_files(tmp_path: Path) -> None:
    cam = tmp_path / "camera_a"
    cam.mkdir()
    t0 = _tser([0.0, 2.0], [0.0, 2.0], fidx=[0, 2], confs=[0.8, 0.6]).assign(
        bbox_y1=[10.0, 12.0], bbox_x2=[20.0, 22.0], bbox_y2=[30.0, 32.0]
    )
    t1 = _tser(
        [0.0, 2.0], [100.0, 120.0], tid=1, lbl="child", fidx=[0, 2], confs=[0.9, 0.7]
    ).assign(bbox_y1=[110.0, 130.0], bbox_x2=[130.0, 150.0], bbox_y2=[160.0, 180.0])
    pd.concat([t0, t1], ignore_index=True).to_csv(cam / "tracks_2d.csv", index=False)

    parts = [
        _pser(
            [o, o + 2.0],
            ys=[o + 1.0, o + 3.0],
            zs=[o + 2.0, o + 4.0],
            cs=[0.8, 0.6],
            ts=[0.0, 2.0],
            tid=tid,
            lbl=lbl,
            kp=kp,
        ).assign(frame_idx=[0, 2])
        for tid, lbl, o in [(0, "parent", 0.0), (1, "child", 10.0)]
        for kp in ("kp_000", "kp_001")
    ]
    pd.concat(parts, ignore_index=True).to_csv(cam / "pose_3d.csv", index=False)

    s = ip.interpolate_camera_outputs(
        InterpolationConfig(camera_dir=str(cam), target_fps=1.0)
    )
    to = pd.read_csv(cam / "tracks_2d_interpolated.csv")
    po = pd.read_csv(cam / "pose_3d_interpolated.csv")
    sjson = json.loads((cam / "interpolation_summary.json").read_text("utf-8"))
    assert s["tracks_rows_output"] == len(to) == 6
    assert s["pose_rows_output"] == len(po) == 12 and sjson["target_fps"] == 1.0
    assert set(to["timestamp_s"].round(5)) == {0.0, 1.0, 2.0}

    pm = to[(to["track_id"] == 0) & (to["timestamp_s"] == 1.0)].iloc[0]
    assert (pm["bbox_x1"], pm["track_confidence"]) == (1.0, 0.7)
    km = po[
        (po["track_id"] == 1)
        & (po["keypoint_name"] == "kp_001")
        & (po["timestamp_s"] == 1.0)
    ].iloc[0]
    assert (km["x_m"], km["keypoint_confidence"]) == (11.0, 0.7)


def test_interpolate_gap_limits_flags_and_non_representable_fps() -> None:
    tg = _tser([0.0, 1.0, 10.0, 11.0], [10.0, 12.0, 100.0, 102.0], fps=1.0)
    rg = ip.interpolate_tracks_2d(tg, np.arange(0.0, 11.5, 1.0), target_fps=1.0)
    rts = set(rg["timestamp_s"])
    assert {0.0, 1.0, 10.0, 11.0} <= rts and {5.0, 6.0}.isdisjoint(rts) and len(rg) < 12

    out = ip.interpolate_tracks_2d(
        _tser([0.0, 2.0], [10.0, 30.0], fps=1.0), np.arange(0.0, 2.5, 1.0), 1.0, 1.0
    )
    assert not out[out["timestamp_s"].isin([0.0, 2.0])]["interpolated"].any()
    mid = out[out["timestamp_s"] == 1.0]
    assert mid["interpolated"].all() and mid.iloc[0]["bbox_x1"] == 20.0

    t5, g5 = _tser([0.0, 5.0], [10.0, 60.0], fps=1.0), np.arange(0.0, 5.5, 1.0)
    assert 2.0 not in set(ip.interpolate_tracks_2d(t5, g5, 1.0, 1.0)["timestamp_s"])
    wide = ip.interpolate_tracks_2d(t5, g5, 1.0, 5.0)
    assert (
        2.0 in set(wide["timestamp_s"])
        and wide[wide["timestamp_s"] == 2.0]["interpolated"].all()
    )

    fps, base, n = 6.0, 4974, 12
    ts6 = [(base + k) / fps for k in range(n)]
    t6 = _tser(ts6, [float(k) for k in range(n)], fidx=[base + k for k in range(n)])
    out6 = ip.interpolate_tracks_2d(
        t6, ip._build_target_timestamps(t6, pd.DataFrame(), fps), fps
    )
    assert int((~out6["interpolated"]).sum()) == n


@pytest.mark.parametrize(
    "end_s,lo,hi,exp",
    [(40.0, 5.0, 34.9, []), (3.0, 1.0, 1.7, [1.0, 1.2, 1.4, 1.6]), (3.0, 1.0, 2.1, [])],
)
def test_interpolate_real_frame_gap_thresholds(
    end_s: float, lo: float, hi: float, exp: list[float]
) -> None:
    grid = np.round(np.arange(0.0, end_s, 0.2), 6)
    seen = grid[(grid < lo) | (grid > hi)]
    df = _tser(list(seen), [100.0 * float(t) for t in seen], fps=5.0)
    out = ip.interpolate_tracks_2d(df, grid, target_fps=5.0, max_gap_seconds=1.0)
    filled = out[out["interpolated"]]
    assert sorted(np.round(filled["timestamp_s"], 6)) == exp
    if exp:
        assert np.allclose(filled["bbox_x1"], 100.0 * filled["timestamp_s"])


def test_camera_outputs_extracted_times_window_guard_and_frame_idx(
    tmp_path: Path,
) -> None:
    # Off-grid blocks kept; short gap spanning two windows (10.2 missing) NOT filled.
    cam1 = tmp_path / "cam1"
    (cam1 / "frames").mkdir(parents=True)
    ts1 = [10.0, 10.2, 10.4, 10.6, 100.25, 100.45, 100.65, 100.85]
    idx1 = pd.DataFrame(
        {
            "frame_idx": range(8),
            "timestamp_s": ts1,
            "image_name": [f"frame_{i + 1:06d}.jpg" for i in range(8)],
            "window_name": ["a", "a", "b", "b", "c", "c", "c", "c"],
        }
    )
    idx1.to_csv(cam1 / "frames" / "frame_index.csv", index=False)
    seen = [10.0, 10.4, 10.6, 100.45, 100.65, 100.85]
    _tser(seen, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).to_csv(
        cam1 / "tracks_2d.csv", index=False
    )
    pd.DataFrame(columns=_POSE_COLS).to_csv(cam1 / "pose_3d.csv", index=False)

    ip.interpolate_camera_outputs(
        InterpolationConfig(camera_dir=str(cam1), target_fps=5.0)
    )
    out1 = pd.read_csv(cam1 / "tracks_2d_interpolated.csv")
    assert sorted(np.round(out1["timestamp_s"], 6)) == seen
    assert out1["frame_idx"].is_unique

    # Within-window gap (t=0.4 in "a") IS filled; achieved_fps=5.0 & frame_idx preserved.
    cam2 = make_camera_dir(
        tmp_path, "cam2", n_frames=5, fps=5.0, with_extraction_info=True
    )
    fi_p = cam2 / "frames" / "frame_index.csv"
    pd.read_csv(fi_p).assign(window_name="a").to_csv(fi_p, index=False)
    _tser([0.0, 0.2, 0.6, 0.8], [10.0, 20.0, 40.0, 50.0], fps=5.0).to_csv(
        cam2 / "tracks_2d.csv", index=False
    )
    pd.DataFrame(columns=_POSE_COLS).to_csv(cam2 / "pose_3d.csv", index=False)

    s2 = ip.interpolate_camera_outputs(InterpolationConfig(camera_dir=str(cam2)))
    assert s2["target_fps"] == 5.0
    assert list(pd.read_csv(cam2 / "tracks_2d_interpolated.csv")["frame_idx"]) == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert "interpolated" in pd.read_csv(cam2 / "pose_3d_interpolated.csv").columns


# --- Temporal EMA smoothing & confidence-gated infill ---


@pytest.mark.parametrize(
    "xs,tau,exp",
    [
        ([5.0] * 5, 0.5, [5.0] * 5),
        ([0.0, 0.0, 0.0, 10.0, 10.0], _TAU_HALF, [0.625, 1.25, 2.5, 7.5, 8.75]),
        ([1.0, 5.0, 3.0, 8.0, 2.0], 0.0, [1.0, 5.0, 3.0, 8.0, 2.0]),
        ([42.0], 0.5, [42.0]),
    ],
)
def test_ema_pose_3d_basic_cases(xs: list[float], tau: float, exp: list[float]) -> None:
    df = _pser(xs)
    res = ts.smooth_pose_3d(df, tau=tau)
    np.testing.assert_array_almost_equal(res["x_m"].values, exp, decimal=2)
    assert list(res.columns) == list(df.columns) and len(res) == len(df)


def test_ema_confidence_independence_tracks_gaps_and_symmetry() -> None:
    cs = [0.9, 0.3, 0.8, 0.1, 0.7]
    r_c = ts.smooth_pose_3d(_pser(cs=cs), tau=0.5)
    np.testing.assert_array_almost_equal(r_c["keypoint_confidence"].values, cs)

    comb = pd.concat([_pser([0.0, 0.0, 10.0], tid=0), _pser([100.0] * 3, tid=1)])
    rc = ts.smooth_pose_3d(comb.reset_index(drop=True), tau=_TAU_HALF)
    np.testing.assert_array_almost_equal(
        rc[rc["track_id"] == 1]["x_m"].values, [100.0] * 3
    )

    t_st = _tser([0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 10.0, 10.0], fps=1.0)
    np.testing.assert_array_almost_equal(
        ts.smooth_tracks_2d(t_st, tau=_TAU_HALF)["bbox_x1"].values,
        [1.25, 2.5, 7.5, 8.75],
        decimal=2,
    )
    tc = _tser([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0], fps=1.0, confs=cs)
    np.testing.assert_array_almost_equal(
        ts.smooth_tracks_2d(tc, tau=0.5)["track_confidence"].values, cs
    )

    dg = _pser([0.0, 0.0, 0.0, 10.0, 10.0], ts=[0.0, 1.0, 2.0, 10.0, 11.0])
    vg = ts.smooth_pose_3d(dg, tau=_TAU_HALF, max_gap=2.0).sort_values("timestamp_s")
    assert vg["x_m"].iloc[3] == 10.0 and vg["x_m"].iloc[4] == 10.0

    dn = _pser([0.0, 0.0, 10.0], ts=[0.0, 1.0, 2.0])
    vn = ts.smooth_pose_3d(dn, tau=_TAU_HALF, max_gap=2.0).sort_values("timestamp_s")
    np.testing.assert_array_almost_equal(vn["x_m"].values, [1.25, 2.5, 7.5], decimal=2)

    vs = (
        ts.smooth_pose_3d(_pser([0.0] * 5 + [10.0] * 5), tau=_TAU_HALF)
        .sort_values("timestamp_s")["x_m"]
        .values
    )
    assert abs((vs[4] + vs[5]) / 2.0 - 5.0) < 0.1 and abs(vs[4] + vs[5] - 10.0) < 0.1


def test_infill_behavior_run_limits_and_time_gap_isolation() -> None:
    df = _pser([10.0, 999.0, 20.0], ys=[10.0, 999.0, 20.0], cs=[0.9, 0.05, 0.9])
    out = ts.infill_low_confidence_keypoints(df, conf_threshold=0.3, max_infill_run=3)
    assert (
        abs(out["x_m"].iloc[1] - 15.0) < 0.01 and abs(out["y_m"].iloc[1] - 15.0) < 0.01
    )
    assert out["keypoint_confidence"].iloc[1] <= 0.3
    assert bool(out["interpolated"].iloc[1]) is True
    assert not out[out["timestamp_s"].isin([0.0, 2.0])]["interpolated"].any()

    for xs, cs in [([10.0, 15.0, 20.0], [0.9, 0.8, 0.9]), ([1.0, 2.0, 3.0], [0.1] * 3)]:
        r = ts.infill_low_confidence_keypoints(_pser(xs, cs=cs), 0.3)
        np.testing.assert_array_almost_equal(r["x_m"].values, xs)

    comb = pd.concat([df, _pser([100.0] * 3, tid=1)], ignore_index=True)
    rc = ts.infill_low_confidence_keypoints(comb, conf_threshold=0.3)
    assert abs(rc[rc["track_id"] == 0]["x_m"].iloc[1] - 15.0) < 0.01

    d_long = _pser(
        [10.0] + [999.0] * 5 + [20.0],
        ys=[10.0] + [999.0] * 5 + [20.0],
        cs=[0.9] + [0.05] * 5 + [0.9],
    )
    r_long = ts.infill_low_confidence_keypoints(d_long, 0.3, 3)
    np.testing.assert_array_equal(r_long["x_m"].values[1:6], [999.0] * 5)
    d_short = _pser(
        [10.0, 999.0, 999.0, 999.0, 20.0],
        ys=[10.0, 999.0, 999.0, 999.0, 20.0],
        cs=[0.9, 0.05, 0.05, 0.05, 0.9],
    )
    r_short = ts.infill_low_confidence_keypoints(d_short, 0.3, 3)
    np.testing.assert_array_almost_equal(r_short["x_m"].values[1:4], [12.5, 15.0, 17.5])

    t_gap = list(np.round(np.arange(0, 2.0, 0.2), 6)) + list(
        np.round(np.arange(62, 64, 0.2), 6)
    )
    pg = _pser(
        [10.0] * 9 + [500.0] + [900.0] * 10,
        ys=[0.0] * 20,
        cs=[0.9] * 9 + [0.05] + [0.9] * 10,
        ts=t_gap,
    )
    og = ts.infill_low_confidence_keypoints(pg, 0.3, max_infill_run=3)
    assert og.loc[np.isclose(og["timestamp_s"], 1.8), "x_m"].iloc[0] == 10.0


def test_conf_gate_and_infilled_default_threshold_smoothing() -> None:
    raw = [1.0, 5.0, 3.0, 8.0, 2.0]
    np.testing.assert_array_almost_equal(
        ts.smooth_pose_3d(_pser(raw), _TAU_HALF, conf_gate=0.3)["x_m"].values, raw
    )
    spk = _pser([10.0, 10.0, 50.0, 10.0, 10.0], cs=[0.9, 0.9, 0.05, 0.9, 0.9])
    vals = ts.smooth_pose_3d(spk, _TAU_HALF, conf_gate=0.3)["x_m"].values
    assert list(vals[[0, 1, 3, 4]]) == [10.0] * 4 and vals[2] < 50.0

    step = [0.0, 0.0, 10.0, 10.0, 10.0]
    assert not np.allclose(
        ts.smooth_pose_3d(_pser(step), _TAU_HALF, conf_gate=0.0)["x_m"].values, step
    )

    df = _pser([0.0, 0.0, 999.0, 10.0, 10.0], cs=[0.9, 0.9, 0.05, 0.9, 0.9])
    inf = ts.infill_low_confidence_keypoints(df, conf_threshold=0.3, max_infill_run=3)
    assert inf["keypoint_confidence"].iloc[2] < 0.3
    inf.loc[[0, 1, 3, 4], "x_m"] = [0.0, 2.0, 10.0, 10.0]
    sm = ts.smooth_pose_3d(inf, tau=_TAU_HALF, conf_gate=0.3)
    assert sm["x_m"].iloc[2] != float(inf["x_m"].iloc[2])
    assert sm["x_m"].iloc[1] == 2.0 and sm["x_m"].iloc[3] == 10.0


def test_smooth_camera_outputs_cli_and_disable_infill(tmp_path: Path) -> None:
    cam = tmp_path / "camera_a"
    cam.mkdir()
    fl = [False, False, True, False, False]
    _pser([0.0, 0.0, 10.0, 10.0, 10.0]).assign(interpolated=fl).to_csv(
        cam / "pose_3d_interpolated.csv", index=False
    )
    _tser([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 10.0, 10.0, 10.0], fps=1.0).assign(
        interpolated=fl
    ).to_csv(cam / "tracks_2d_interpolated.csv", index=False)

    ts.smooth_camera_outputs(
        SmoothingConfig(camera_dir=str(cam), tau=0.5, conf_threshold=0.3, conf_gate=0.3)
    )
    assert bool(pd.read_csv(cam / "pose_3d_smooth.csv").iloc[2]["interpolated"]) is True
    assert (
        bool(pd.read_csv(cam / "tracks_2d_smooth.csv").iloc[2]["interpolated"]) is True
    )
    s = json.loads((cam / "smoothing_summary.json").read_text("utf-8"))
    assert (s["tau"], s["conf_threshold"], s["conf_gate"]) == (0.5, 0.3, 0.3)
    assert (s["pose_rows"], s["tracks_rows"]) == (5, 5)

    cam2 = tmp_path / "cam_no_infill"
    cam2.mkdir()
    _pser([10.0, 999.0, 20.0], cs=[0.9, 0.05, 0.9]).to_csv(
        cam2 / "pose_3d_interpolated.csv", index=False
    )
    _tser([0.0, 1.0, 2.0], [10.0, 15.0, 20.0], fps=1.0).to_csv(
        cam2 / "tracks_2d_interpolated.csv", index=False
    )
    ts.smooth_camera_outputs(
        SmoothingConfig(camera_dir=str(cam2), tau=0.0, max_infill_gap_s=0.0)
    )
    out2 = pd.read_csv(cam2 / "pose_3d_smooth.csv")
    assert out2["x_m"].iloc[1] == 999.0 and not out2["interpolated"].any()

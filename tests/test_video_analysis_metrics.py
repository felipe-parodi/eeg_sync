"""Tests for per-block pose metrics, quality verdicts, and task-level sync chance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gaze_analysis.config import SessionBlock
from gaze_analysis.synchrony import compute_torso_proximity
from tests.factories import TORSO_KPS, make_body_pose, make_pose_df, make_report_camera
from video_analysis import pose_metrics as pm
from video_analysis._common import write_json
from video_analysis.session_report import collect_task_rows

TASK_BLOCKS = [
    SessionBlock("grocery_part1", 0.0, 150.0),
    SessionBlock("grocery_part2", 160.0, 200.0),
    SessionBlock("storybook", 220.0, 399.0),
]


def _noisy_pose(
    n: int = 100, fps: float = 30.0, px: float = 300.0, cx: float = 500.0
) -> pd.DataFrame:
    return make_pose_df(
        n_frames=n,
        fps=fps,
        parent_xy=(px, 300.0),
        child_xy=(cx, 300.0),
        noise_std=2.0,
        use_role_labels=True,
    )


def _upright_pose(
    n: int, px: float = 300.0, cx: float = 600.0, pt: float = 80.0, ct: float = 40.0
) -> pd.DataFrame:
    cols = (
        "frame_idx timestamp_s track_id track_label keypoint_name "
        "x_m y_m z_m keypoint_confidence"
    ).split()
    rows = [
        (f, f / 5.0, tid, lbl, kp, x + dx, y, 0.0, 0.9)
        for f in range(n)
        for tid, lbl, x, t in ((0, "parent", px, pt), (1, "child", cx, ct))
        for kp, dx, y in (
            ("kp_005", -10.0, 300.0 - t),
            ("kp_006", 10.0, 300.0 - t),
            ("kp_011", -8.0, 300.0),
            ("kp_012", 8.0, 300.0),
        )
    ]
    return pd.DataFrame(rows, columns=cols)


def _session_pose(seconds: float = 400.0) -> pd.DataFrame:
    ts = np.round(np.arange(0, seconds, 0.2), 6)
    rng = np.random.default_rng(5)
    sh = np.cumsum(rng.normal(0, 4, len(ts)))
    own = np.cumsum(rng.normal(0, 4, len(ts)))
    return make_body_pose(ts, sh, 0.6 * sh + 0.4 * own)


@pytest.fixture(scope="module")
def task_sync_results() -> dict[str, Any]:
    """Compute the expensive 68,000-row task-sync pose metrics once per module."""
    return pm.compute_per_block_metrics(
        _session_pose(), TASK_BLOCKS, parent_id=0, child_id=1
    )


def _write_task_camera(
    session: Path, with_task_file: bool, parts: str | None = None
) -> None:
    specs = [
        ("grocery_part1", 0.0, 150.0, 0.30, 0.05, 12),
        ("grocery_part2", 160.0, 200.0, 0.10, None, 3),
    ]
    summary, wins = [], []
    for name, s, e, sync, ch, nw in specs:
        row: dict[str, Any] = {
            "block": name,
            "block_start_s": s,
            "block_end_s": e,
            "block_frames": 100,
            "frames_with_both": 90,
            "coverage_both": 0.9,
            "valid_seconds_both": 150.0,
            "sync_mean": sync,
            "sync_n_windows": nw,
        }
        if ch is not None:
            row.update(sync_chance_mean=ch, sync_minus_chance=sync - ch)
        summary.append(row)
        wins += [{"block": name, "sync_r": sync, "segment_id": 0}] * nw
    cam = make_report_camera(
        session, "camera_b", 0.9, blocks=summary, with_gaze=False, with_overlay=False
    )
    pd.DataFrame(wins).assign(window_start_s=0.0, window_end_s=20.0).to_csv(
        cam / "pose_metrics_sync.csv", index=False
    )
    if with_task_file:
        tc = {
            "task": "grocery",
            "parts": parts or "grocery_part1;grocery_part2",
            "sync_n_windows": 15,
            "sync_chance_mean": 0.02,
            "sync_chance_sd": 0.03,
            "sync_chance_n_shifts": 10,
        }
        pd.DataFrame([tc]).to_csv(cam / pm.TASK_SYNC_CHANCE_CSV, index=False)


# --- Per-block pose metrics, coverage & quality verdicts ---


def test_compute_per_block_basic_multi_and_empty() -> None:
    pose = _noisy_pose(100, 30.0, 300.0, 500.0)
    res = pm.compute_per_block_metrics(pose, [SessionBlock("test", 0.0, 3.0, "#999")])
    prox = res["proximity_df"]
    assert not prox.empty and prox["block"].iloc[0] == "test"
    assert 180.0 < prox["torso_distance_px"].mean() < 220.0
    st = res["block_stats"][0]
    assert st["block"] == "test"
    assert {"proximity_mean", "proximity_std", "proximity_n_frames"} <= set(st)

    blks = [SessionBlock("a", 0.0, 1.5, "#999"), SessionBlock("b", 2.0, 3.3, "#999")]
    multi = pm.compute_per_block_metrics(pose, blks)
    assert set(multi["proximity_df"]["block"]) == {"a", "b"}
    assert len(multi["block_stats"]) == 2

    empty = pm.compute_per_block_metrics(
        _noisy_pose(10), [SessionBlock("x", 100.0, 200.0)]
    )
    assert empty["proximity_df"].empty and empty["xcorr_df"].empty
    assert empty["block_stats"][0]["metrics_version"] == pm.METRICS_VERSION


def test_compute_per_block_xcorr_body_sync_chance_and_verdict() -> None:
    rxc = pm.compute_per_block_metrics(
        _noisy_pose(300, 30.0), [SessionBlock("t", 0.0, 10.0)]
    )
    assert not rxc["xcorr_df"].empty
    assert {"peak_xcorr", "peak_lag_s"} <= set(rxc["xcorr_df"].columns)

    blk = [SessionBlock("b", 0.0, 120.0, "#999")]
    st = pm.compute_per_block_metrics(_noisy_pose(720, 6.0), blk, frame_rate=6.0)[
        "block_stats"
    ][0]
    assert st["xcorr_minus_chance"] == pytest.approx(
        st["xcorr_mean"] - st["xcorr_chance_mean"]
    )
    req = set(
        "sync_mean sync_chance_mean sync_minus_chance sync_n_windows "
        "valid_seconds_both n_segments longest_segment_s quality_verdict quality_reasons".split()
    )
    assert req <= set(st)
    assert st["sync_minus_chance"] == pytest.approx(
        st["sync_mean"] - st["sync_chance_mean"]
    )
    assert st["quality_verdict"] in {"usable", "check", "insufficient"}


def test_block_coverage_and_tracking_coverage() -> None:
    pose = _noisy_pose(100, 10.0)
    pose = pose[~((pose.track_id == 1) & (pose.timestamp_s >= 5.0))]
    blks = [SessionBlock("task", 0.0, 9.9), SessionBlock("empty", 50.0, 60.0)]
    res = pm.compute_per_block_metrics(pose, blks, frame_rate=10.0)
    by_b = {s["block"]: s for s in res["block_stats"]}
    t = by_b["task"]
    counts = (
        t["block_frames"],
        t["frames_with_parent"],
        t["frames_with_child"],
        t["frames_with_both"],
    )
    assert counts == (100, 100, 50, 50)
    assert t["coverage_both"] == 0.5 and t["low_coverage"] is False
    assert (
        by_b["empty"]["frames_with_both"] == 0 and by_b["empty"]["low_coverage"] is True
    )

    both = list(np.round(np.arange(0, 30, 0.2), 6)) + list(
        np.round(np.arange(50, 60, 0.2), 6)
    )
    sp = make_pose_df(timestamps=both, keypoints=TORSO_KPS)
    cov = pm.block_coverage(sp, SessionBlock("b", 0.0, 100.0, "#999"), 5.0)
    assert cov["valid_seconds_both"] == pytest.approx(len(both) / 5.0)
    assert cov["n_segments"] == 2 and cov["longest_segment_s"] == pytest.approx(30.0)


@pytest.mark.parametrize(
    "vs,cov,nw,exp,sub",
    [
        (400.0, 0.9, 20, "usable", ""),
        (300.0, 0.9, 10, "usable", ""),
        (400.0, 0.3, 20, "check", "30%"),
        (400.0, 0.9, 1, "check", "synchrony"),
        (300.0, 0.9, 5, "check", "synchrony"),
        (20.0, 0.1, 0, "insufficient", "20 s"),
        (100.0, 0.9, 20, "insufficient", "100 s"),
        (float("nan"), float("nan"), 10, "insufficient", ""),
        (float("inf"), float("inf"), 10, "insufficient", ""),
        (None, None, 10, "insufficient", ""),
    ],
)
def test_quality_verdict_levels_thresholds_and_fail_closed(
    vs: float | None, cov: float | None, nw: int, exp: str, sub: str
) -> None:
    row = {"valid_seconds_both": vs, "coverage_both": cov, "sync_n_windows": nw}
    v, r = pm.quality_verdict(row)
    assert v == exp
    assert r == "" if exp == "usable" else bool(r) and (not sub or sub in r)


# --- Torso ruler, body-scaled proximity, plots, chance shifts & strict JSON ---


def test_torso_ruler_scaled_proximity_zoom_conf_and_min_frames() -> None:
    pose = _upright_pose(50)
    prox = compute_torso_proximity(pose, 0, 1)
    assert np.allclose(prox["parent_torso_px"], 80.0)
    assert np.allclose(prox["child_torso_px"], 40.0)

    blks = [SessionBlock("grocery", 0.0, 30.0, "#999")]
    sn = pm.compute_per_block_metrics(pose, blks, frame_rate=5.0)["block_stats"][0]
    exp = np.hypot(300.0, 20.0) / 60.0
    assert sn["body_scale_px"] == pytest.approx(60.0)
    assert sn["proximity_scaled_median"] == pytest.approx(exp)
    assert sn["proximity_scaled_mean"] == pytest.approx(exp)

    far = pose.assign(x_m=pose["x_m"] / 2, y_m=pose["y_m"] / 2)
    sf = pm.compute_per_block_metrics(far, blks, frame_rate=5.0)["block_stats"][0]
    assert sf["proximity_median"] == pytest.approx(sn["proximity_median"] / 2)
    assert sf["proximity_scaled_median"] == pytest.approx(sn["proximity_scaled_median"])

    nh = _upright_pose(120)
    bad = (
        (nh["track_id"] == 0)
        & (nh["keypoint_name"] == "kp_011")
        & (nh["frame_idx"] < 60)
    )
    nh.loc[bad, "y_m"] += 200.0
    nh.loc[bad, "keypoint_confidence"] = 0.1
    st_nh = pm.compute_per_block_metrics(nh, blks, frame_rate=5.0)["block_stats"][0]
    assert st_nh["body_scale_px"] == pytest.approx(60.0)

    short = _upright_pose(pm.MIN_RULER_FRAMES - 1)
    ss = pm.compute_per_block_metrics(
        short, [SessionBlock("grocery", 0.0, 100.0)], frame_rate=5.0
    )["block_stats"][0]
    assert "proximity_median" in ss and "proximity_scaled_median" not in ss


def test_plots_stale_sync_cleanup_chance_shifts_and_strict_json(tmp_path: Path) -> None:
    sdf = pd.DataFrame(
        {
            "segment_id": 0,
            "window_start_s": np.arange(14) * 10.0,
            "window_end_s": np.arange(14) * 10.0 + 20.0,
            "sync_r": np.linspace(0.1, 0.5, 14),
            "block": ["grocery"] * 12 + ["storybook"] * 2,
        }
    )
    pstats = [
        {
            "block": "grocery",
            "sync_mean": 0.3,
            "sync_chance_mean": 0.0,
            "sync_n_windows": 12,
        },
        {
            "block": "storybook",
            "sync_mean": 0.45,
            "sync_chance_mean": 0.0,
            "sync_n_windows": 2,
        },
    ]
    pblks = [
        SessionBlock("grocery", 0.0, 120.0),
        SessionBlock("storybook", 120.0, 200.0),
    ]
    pm.plot_synchrony(sdf, pstats, pblks, tmp_path / "pose_synchrony")
    assert (tmp_path / "pose_synchrony.png").stat().st_size > 0
    assert (tmp_path / "pose_synchrony.svg").exists()

    sblk = [SessionBlock("grocery_part1", 0.0, 12.0)]
    pres = pm.compute_per_block_metrics(
        _upright_pose(60, 300.0, 500.0), sblk, frame_rate=5.0
    )
    pm.plot_proximity(pres["proximity_df"], sblk, tmp_path / "prox")
    assert (tmp_path / "prox.png").stat().st_size > 0
    assert (tmp_path / "prox.svg").exists()

    sd = tmp_path / "stale"
    sd.mkdir()
    (sd / "pose_metrics_sync.csv").write_text("old", "utf-8")
    for ext in ("png", "svg"):
        (sd / f"pose_synchrony.{ext}").write_bytes(b"old")
    pm.save_sync_outputs(
        sd, pd.DataFrame(), [{"block": "grocery"}], [SessionBlock("grocery", 0.0, 10.0)]
    )
    w = pd.read_csv(sd / "pose_metrics_sync.csv")
    assert w.empty
    assert {"window_start_s", "window_end_s", "sync_r", "block"} <= set(w.columns)
    assert not (sd / "pose_synchrony.png").exists()
    assert not (sd / "pose_synchrony.svg").exists()

    walk = np.cumsum(np.random.default_rng(3).normal(0, 4, 1500))
    lp = _upright_pose(1500)
    lp["x_m"] += walk[lp["frame_idx"].to_numpy()]
    ls = pm.compute_per_block_metrics(
        lp, [SessionBlock("grocery", 0.0, 300.0)], frame_rate=5.0
    )["block_stats"][0]
    assert ls["metrics_version"] == pm.METRICS_VERSION
    assert ls["sync_chance_n_shifts"] >= 3 and "sync_chance_sd" in ls

    one = pm.compute_per_block_metrics(
        _upright_pose(1, 300.0, 500.0),
        [SessionBlock("grocery_part1", 0.0, 1.0)],
        frame_rate=5.0,
    )
    oj = tmp_path / "pose_metrics_summary.json"
    write_json(oj, one["block_stats"])
    raw = oj.read_text("utf-8")
    assert "NaN" not in raw and json.loads(raw)[0]["proximity_std"] is None


# --- Task-level synchrony chance (module-scoped fixture) ---


def test_task_name_empty_save_and_pooled_chance(
    tmp_path: Path, task_sync_results: dict[str, Any]
) -> None:
    assert pm.task_name("grocery_part2") == "grocery"
    assert pm.task_name("storybook") == "storybook"
    pm.save_task_sync_chance(tmp_path, pd.DataFrame())
    w = pd.read_csv(tmp_path / pm.TASK_SYNC_CHANCE_CSV)
    assert w.empty and {"task", "parts", "sync_chance_mean"} <= set(w.columns)

    by_b = {s["block"]: s for s in task_sync_results["block_stats"]}
    assert by_b["grocery_part2"]["sync_n_windows"] > 0
    assert "sync_chance_mean" not in by_b["grocery_part2"]
    assert "sync_chance_mean" in by_b["grocery_part1"]

    tbl = task_sync_results["task_sync_chance"].set_index("task")
    g = tbl.loc["grocery"]
    n_g = int(task_sync_results["sync_df"]["block"].str.startswith("grocery").sum())
    assert g["parts"] == "grocery_part1;grocery_part2" and g["sync_n_windows"] == n_g
    assert g["sync_n_windows"] >= pm.MIN_SYNC_WINDOWS
    assert np.isfinite(g["sync_chance_mean"]) and g["sync_chance_n_shifts"] >= 3

    sp, st = by_b["storybook"], tbl.loc["storybook"]
    assert st["sync_chance_mean"] == sp["sync_chance_mean"]
    assert st["sync_chance_n_shifts"] == sp["sync_chance_n_shifts"]

    # End-to-end: pose metrics -> task table keeps chance for every usable task.
    cam = tmp_path / "1020v4" / "camera_b"
    cam.mkdir(parents=True)
    bm = {b.name: b for b in TASK_BLOCKS}
    stats = [
        {
            **r,
            "block_start_s": bm[r["block"]].start_s,
            "block_end_s": bm[r["block"]].end_s,
        }
        for r in task_sync_results["block_stats"]
    ]
    (cam / "pose_metrics_summary.json").write_text(json.dumps(stats), "utf-8")
    pm.save_sync_outputs(cam, task_sync_results["sync_df"], stats, TASK_BLOCKS)
    pm.save_task_sync_chance(cam, task_sync_results["task_sync_chance"])

    tasks = collect_task_rows(tmp_path / "1020v4").set_index("task")
    for t in ("grocery", "storybook"):
        row = tasks.loc[t]
        if row["sync_n_windows"] >= pm.MIN_SYNC_WINDOWS:
            assert np.isfinite(row["sync_chance_mean"]), t
            diff = row["sync_minus_chance"] - (
                row["sync_mean"] - row["sync_chance_mean"]
            )
            assert abs(diff) < 1e-9


def test_adjacent_pieces_stay_unmerged_and_mismatched_windows_get_no_chance() -> None:
    pose = _session_pose(220.0)
    full_b = [
        SessionBlock("play_part1", 0.0, 100.0),
        SessionBlock("play_part2", 100.2, 200.0),
    ]
    rf = pm.compute_per_block_metrics(pose, full_b, parent_id=0, child_id=1)
    tf = rf["task_sync_chance"].set_index("task")
    assert tf.loc["play", "sync_n_windows"] == len(rf["sync_df"])
    assert np.isfinite(tf.loc["play", "sync_chance_mean"])

    # Bug 13a regression: touching short tail (<20 s) must not alter play_part1's chance.
    solo_b = [SessionBlock("play_part1", 0.0, 100.0)]
    tail_b = [
        SessionBlock("play_part1", 0.0, 100.0),
        SessionBlock("play_part2", 100.2, 105.0),
    ]
    rs = pm.compute_per_block_metrics(pose, solo_b, parent_id=0, child_id=1)
    rt = pm.compute_per_block_metrics(pose, tail_b, parent_id=0, child_id=1)
    c_tail = rt["task_sync_chance"].set_index("task").loc["play", "sync_chance_mean"]
    c_solo = rs["task_sync_chance"].set_index("task").loc["play", "sync_chance_mean"]
    assert c_tail == c_solo

    tamp = rf["sync_df"].iloc[:-1].copy()
    bad = pm.compute_task_sync_chance(
        pose, full_b, tamp, parent_id=0, child_id=1
    ).set_index("task")
    assert pd.isna(bad.loc["play", "sync_chance_mean"])


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_task_chance_explicit_nonfinite_does_not_fallback(
    tmp_path: Path, bad_val: float
) -> None:
    sess = tmp_path / f"s_{bad_val}"
    _write_task_camera(sess, with_task_file=True)
    sp = sess / "camera_b" / "pose_metrics_summary.json"
    rows = [{**r, "sync_chance_mean": 0.05} for r in json.loads(sp.read_text("utf-8"))]
    sp.write_text(json.dumps(rows), "utf-8")
    tp = sess / "camera_b" / pm.TASK_SYNC_CHANCE_CSV
    pd.read_csv(tp).assign(sync_chance_mean=bad_val).to_csv(tp, index=False)

    g = collect_task_rows(sess).set_index("task").loc["grocery"]
    assert pd.isna(g["sync_chance_mean"]) and pd.isna(g["sync_minus_chance"])


def test_task_table_uses_or_ignores_task_chance_file(tmp_path: Path) -> None:
    _write_task_camera(tmp_path / "ok", with_task_file=True)
    g = collect_task_rows(tmp_path / "ok").set_index("task").loc["grocery"]
    sm = (12 * 0.30 + 3 * 0.10) / 15
    assert abs(g["sync_mean"] - sm) < 1e-9 and g["sync_chance_mean"] == 0.02
    assert abs(g["sync_minus_chance"] - (sm - 0.02)) < 1e-9
    assert g["sync_chance_n_shifts"] == 10 and g["quality_verdict"] == "usable"

    _write_task_camera(tmp_path / "stale", with_task_file=True, parts="grocery_part1")
    gs = collect_task_rows(tmp_path / "stale").set_index("task").loc["grocery"]
    assert pd.isna(gs["sync_chance_mean"]) and pd.isna(gs["sync_minus_chance"])

    _write_task_camera(tmp_path / "none", with_task_file=False)
    gn = collect_task_rows(tmp_path / "none").set_index("task").loc["grocery"]
    assert pd.isna(gn["sync_chance_mean"])

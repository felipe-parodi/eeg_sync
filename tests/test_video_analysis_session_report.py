"""Tests for the per-session metrics table, task aggregation, and HTML report."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.factories import make_report_camera
from video_analysis import session_report as sr


def _sync_block(**kw: Any) -> list[dict[str, Any]]:
    base: dict[str, Any] = {
        "block": "grocery",
        "block_start_s": 100.0,
        "block_end_s": 200.0,
        "block_frames": 601,
        "frames_with_both": 540,
        "coverage_both": 0.9,
        "low_coverage": False,
        "proximity_mean": 120.0,
        "xcorr_mean": 0.5,
    }
    return [{**base, **kw}]


def _write_split_session(
    session: Path,
    *,
    with_valid_and_clips: bool = False,
    version: str | None = None,
) -> Path:
    specs = [
        ("grocery_part1", 100.0, 150.0, 300, 150, 0.3, 0.05, 4, 50.0),
        ("grocery_part2", 200.0, 260.0, 360, 300, 0.1, 0.01, 6, 100.0),
        ("storybook", 400.0, 500.0, 600, 540, 0.5, 0.00, 10, 90.0),
    ]
    blocks, srows = [], []
    for name, s, e, nf, nb, sync, ch, nw, vs in specs:
        row: dict[str, Any] = {
            "block": name,
            "block_start_s": s,
            "block_end_s": e,
            "block_frames": nf,
            "frames_with_both": nb,
            "coverage_both": nb / nf,
            "low_coverage": nb / nf < 0.5,
            "sync_mean": sync,
            "sync_chance_mean": ch,
            "sync_minus_chance": sync - ch,
            "sync_n_windows": nw,
        }
        if with_valid_and_clips:
            row["valid_seconds_both"] = vs
        if version is not None:
            row["metrics_version"] = version
        blocks.append(row)
        srows += [{"block": name, "sync_r": sync, "segment_id": 0}] * nw

    cam = make_report_camera(
        session, "camera_a", 0.5, blocks=blocks, with_gaze=False, with_overlay=False
    )
    prox = {
        "frame_idx": range(990),
        "timestamp_s": range(990),
        "torso_distance_px": [10.0] * 150 + [40.0] * 300 + [25.0] * 540,
        "block": ["grocery_part1"] * 150
        + ["grocery_part2"] * 300
        + ["storybook"] * 540,
    }
    pd.DataFrame(prox).to_csv(cam / "pose_metrics_proximity.csv", index=False)
    pd.DataFrame(srows).assign(window_start_s=0.0, window_end_s=20.0).to_csv(
        cam / "pose_metrics_sync.csv", index=False
    )
    gaze = [
        {
            "block": "grocery_part1",
            "n_frames": 100,
            "mutual_gaze_pct": 10.0,
            "mutual_gaze_chance_pct": 2.0,
        },
        {
            "block": "grocery_part2",
            "n_frames": 300,
            "mutual_gaze_pct": 2.0,
            "mutual_gaze_chance_pct": 2.0,
        },
        {
            "block": "storybook",
            "n_frames": 500,
            "mutual_gaze_pct": 5.0,
            "mutual_gaze_chance_pct": 1.0,
        },
    ]
    (cam / "gaze_metrics_summary.json").write_text(json.dumps(gaze), "utf-8")
    if with_valid_and_clips:
        for n in ("grocery_part1", "grocery_part1_end", "storybook", "storybook_end"):
            (cam / f"overlay_{n}.mp4").write_bytes(b"")
    return cam


# --- Session-level collection, outputs & HTML report ---


def test_collect_session_rows_outputs_and_all_sessions(tmp_path: Path) -> None:
    empty = sr.build_all_sessions_table(tmp_path)
    assert isinstance(empty, pd.DataFrame) and empty.empty

    s = tmp_path / "1010"
    make_report_camera(s, "camera_a", 0.9)
    make_report_camera(s, "camera_b", 0.2)
    rows = sr.collect_session_rows(s)
    assert list(rows["camera_id"]) == ["camera_a", "camera_b"]
    assert (
        set(rows["session_id"]) == {"1010"} and list(rows["block"]) == ["grocery"] * 2
    )
    assert list(rows["low_coverage"]) == [False, True]
    assert list(rows["gaze_mutual_gaze_pct"]) == [2.0, 2.0]
    assert list(rows["tracking_anchors_used"]) == [10, 10]

    make_report_camera(tmp_path / "P003", "camera_a", 0.9, with_gaze=False)
    ng = sr.collect_session_rows(tmp_path / "P003")
    assert len(ng) == 1 and not any(c.startswith("gaze_") for c in ng.columns)

    make_report_camera(tmp_path / "1011", "camera_a", 0.8)
    for sid in ("1010", "1011"):
        sr.write_session_outputs(tmp_path / sid)
    (tmp_path / "portal_jobs").mkdir()
    assert (s / "session_metrics.csv").exists() and (s / "report.html").exists()
    assert sorted(sr.build_all_sessions_table(tmp_path)["session_id"].unique()) == [
        "1010",
        "1011",
    ]


def test_report_low_coverage_overlays_and_body_synchrony(tmp_path: Path) -> None:
    s_low = tmp_path / "1012_low"
    make_report_camera(s_low, "camera_a", 0.2)
    h_low = sr.render_report_html(s_low, sr.collect_session_rows(s_low))
    assert "1012_low" in h_low and "Low coverage" in h_low
    assert 'href="camera_a/overlay_grocery.mp4"' in h_low

    s_ok = tmp_path / "1012_ok"
    b_ok = _sync_block(
        sync_mean=0.21, sync_chance_mean=0.03, sync_minus_chance=0.18, sync_n_windows=10
    )
    make_report_camera(s_ok, "camera_a", 0.9, blocks=b_ok)
    h_ok = sr.render_report_html(s_ok, sr.collect_session_rows(s_ok))
    assert "0.21" in h_ok and "(chance 0.03)" in h_ok
    assert "20-second" in h_ok and "0.50" not in h_ok

    s_few = tmp_path / "1019_few"
    b_few = _sync_block(sync_mean=0.77, sync_chance_mean=0.01, sync_n_windows=1)
    make_report_camera(s_few, "camera_a", 0.9, blocks=b_few)
    h_few = sr.render_report_html(s_few, sr.collect_session_rows(s_few))
    assert "0.77" not in h_few and "too few" in h_few


# --- Task-level aggregation, study tables & metrics versioning ---


def test_task_rows_rejoin_parts_by_pooling_and_body_scale(tmp_path: Path) -> None:
    sess = tmp_path / "1019"
    cam = _write_split_session(sess)
    tasks = sr.collect_task_rows(sess).set_index("task")
    g, s = tasks.loc["grocery"], tasks.loc["storybook"]
    assert g["n_parts"] == 2 and g["parts"] == "grocery_part1;grocery_part2"
    assert g["duration_s"] == 110.0
    assert (g["frames_with_both"], g["block_frames"]) == (450, 660)
    assert g["coverage_both"] == pytest.approx(450 / 660)
    assert g["proximity_mean"] == pytest.approx(30.0) and g["proximity_median"] == 40.0
    assert g["proximity_n_frames"] == 450 and g["sync_n_windows"] == 10
    assert g["sync_mean"] == pytest.approx(0.18)
    assert g["sync_chance_mean"] == pytest.approx((4 * 0.05 + 6 * 0.01) / 10)
    assert g["sync_minus_chance"] == pytest.approx(
        g["sync_mean"] - g["sync_chance_mean"]
    )
    assert g["gaze_mutual_gaze_pct"] == pytest.approx(4.0)
    assert g["gaze_mutual_gaze_chance_pct"] == pytest.approx(2.0)
    assert g["gaze_n_frames"] == 400 and "quality_verdict" in tasks.columns
    assert "proximity_scaled_median" not in tasks.columns
    assert tasks["proximity_median"].notna().all()
    assert s["n_parts"] == 1 and s["proximity_median"] == 25.0
    assert s["sync_mean"] == pytest.approx(0.5)

    pp = cam / "pose_metrics_proximity.csv"
    pd.read_csv(pp).assign(
        parent_torso_px=[20.0] * 150 + [60.0] * 300 + [50.0] * 540,
        child_torso_px=[10.0] * 150 + [30.0] * 300 + [30.0] * 540,
    ).to_csv(pp, index=False)
    st = sr.collect_task_rows(sess).set_index("task")
    gs, ss = st.loc["grocery"], st.loc["storybook"]
    assert gs["body_scale_px"] == 40.0 and ss["body_scale_px"] == 40.0
    assert gs["proximity_scaled_median"] == pytest.approx(1.0)
    assert gs["proximity_scaled_mean"] == pytest.approx(0.75)
    assert (gs["proximity_median"] / ss["proximity_median"]) == pytest.approx(
        gs["proximity_scaled_median"] / ss["proximity_scaled_median"]
    )


def test_study_tables_cli_versions_and_empty_corrupt_sessions(tmp_path: Path) -> None:
    _write_split_session(tmp_path / "1019v4", version=sr.METRICS_VERSION)
    _write_split_session(tmp_path / "1020")
    for sid in ("1019v4", "1020"):
        sr.write_session_outputs(tmp_path / sid)
        assert (tmp_path / sid / sr.TASK_METRICS_CSV).exists()
    (tmp_path / "_archive").mkdir()

    r20 = pd.read_csv(tmp_path / "1020" / "session_metrics.csv")
    t20 = pd.read_csv(tmp_path / "1020" / "task_metrics.csv")
    assert (r20["metrics_version"] == "2026-11-16 or earlier").all()
    assert (t20["metrics_version"] == "2026-11-16 or earlier").all()

    legacy = tmp_path / "1012v3"
    legacy.mkdir()
    pd.DataFrame(
        [{"session_id": "1012v3", "camera_id": "camera_a", "block": "grocery"}]
    ).to_csv(legacy / "session_metrics.csv", index=False)
    st = sr.build_all_sessions_task_table(tmp_path)
    assert sorted(st["session_id"].unique()) == ["1019v4", "1020"] and len(st) == 4
    assert sr.ALL_SESSIONS_TASK_CSV == "all_sessions_task_metrics.csv"

    study = sr.build_all_sessions_table(tmp_path).set_index("session_id")
    assert study.loc["1019v4", "metrics_version"].iloc[0] == sr.METRICS_VERSION
    assert study.loc["1012v3", "metrics_version"] == "before-2026-11-16"

    # Empty & corrupt sessions do not crash study aggregation.
    empty, corrupt = tmp_path / "empty_sess", tmp_path / "corrupt_sess"
    empty.mkdir()
    corrupt.mkdir()
    sr.write_session_outputs(empty)
    (corrupt / "task_metrics.csv").write_text("\n", "utf-8")
    (corrupt / "session_metrics.csv").write_text("", "utf-8")
    assert {"session_id", "camera_id", "task"} <= set(
        pd.read_csv(empty / "task_metrics.csv").columns
    )
    assert sorted(
        sr.build_all_sessions_task_table(tmp_path)["session_id"].unique()
    ) == [
        "1019v4",
        "1020",
    ]
    assert "1019v4" in set(sr.build_all_sessions_table(tmp_path)["session_id"])

    cli = tmp_path / "cli"
    _write_split_session(cli / "1019")
    sr.main(["--session-dir", str(cli / "1019"), "--all-sessions-root", str(cli)])
    assert sorted(pd.read_csv(cli / sr.ALL_SESSIONS_TASK_CSV)["task"]) == [
        "grocery",
        "storybook",
    ]


# --- Report HTML: task verdicts, clips, self-containment & Wave-1 guards ---


def test_report_task_table_verdicts_clips_and_self_contained(tmp_path: Path) -> None:
    sess = tmp_path / "1019"
    cam = _write_split_session(sess, with_valid_and_clips=True)
    html = sr.render_report_html(sess, sr.collect_session_rows(sess))

    assert 'class="task-table' in html and "chip--ok" in html and "Usable" in html
    assert "2 min 30 s" in html and "1 min 30 s" in html
    assert 'class="chip__icon" aria-hidden="true">✓<' in html
    assert "joined" in html and "Recommended rule" in html
    assert "<details" in html and "Per piece" in html and "grocery_part2" in html
    assert '<video controls preload="none" src="camera_a/overlay_storybook.mp4"' in html
    assert 'src="camera_a/overlay_storybook_end.mp4"' in html
    assert 'href="camera_a/overlay_storybook.mp4" download' in html
    sb_sec = html.split('data-block="storybook"')[1].split("data-block=")[0]
    assert "overlay_storybook_end.mp4" in sb_sec
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", html)
    assert "@import" not in html and "<link" not in html and "--color-accent" in html

    p = cam / "pose_metrics_summary.json"
    blks = json.loads(p.read_text("utf-8"))
    for b in blks:
        if b["block"] == "storybook":
            b["valid_seconds_both"] = 30.0
    p.write_text(json.dumps(blks), "utf-8")
    sy = pd.read_csv(cam / "pose_metrics_sync.csv")
    kept = pd.concat(
        [sy[sy["block"] != "storybook"], sy[sy["block"] == "storybook"].head(2)]
    )
    kept.to_csv(cam / "pose_metrics_sync.csv", index=False)

    h2 = sr.render_report_html(sess, sr.collect_session_rows(sess))
    assert "chip--insufficient" in h2 and "Not enough data" in h2
    assert "Both people tracked for only 30 s" in h2
    tt = h2.split('class="task-table')[1].split("</table>")[0]
    flat = tt.replace(' <span class="muted">', " ").replace("</span>", "")
    assert "0.18 (chance 0.03)" in flat
    assert "too few unbroken 20-second stretches" in tt and "0.50" not in tt


def test_support_mixing_formatting_guards_and_csv_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = tmp_path / "1022"
    cam = _write_split_session(sess)
    pp = cam / "pose_metrics_summary.json"
    pb = json.loads(pp.read_text("utf-8"))
    pb[0]["frames_with_both"] = 500
    pb[0].pop("sync_chance_mean")
    pb[0].pop("sync_minus_chance")
    pp.write_text(json.dumps(pb), "utf-8")

    gp = cam / "gaze_metrics_summary.json"
    gb = json.loads(gp.read_text("utf-8"))
    gb[0].update(convergence_n_frames=100, convergence_mean=0.5, convergence_chance=0.2)
    gb[1].pop("mutual_gaze_chance_pct", None)
    gb[1].update(convergence_n_frames=200, convergence_mean=0.4)
    gp.write_text(json.dumps(gb), "utf-8")

    g = sr.collect_task_rows(sess).set_index("task").loc["grocery"]
    assert g["coverage_both"] <= 1.0 and g["sync_mean"] == pytest.approx(0.18)
    assert pd.isna(g["sync_chance_mean"]) and pd.isna(g["sync_minus_chance"])
    assert pd.isna(g["gaze_mutual_gaze_chance_pct"])
    assert pd.isna(g["gaze_convergence_chance"])
    assert g["gaze_mutual_gaze_pct"] == pytest.approx(4.0)

    assert (sr._fmt_time(59.8), sr._fmt_time(119.6), sr._fmt_time(float("nan"))) == (
        "1:00",
        "2:00",
        "–",
    )
    assert all(sr._is_missing(v) for v in (np.float32("nan"), float("inf"), pd.NA))
    assert sr._coverage_cell(pd.Series({"coverage_both": float("nan")})) == "–"
    assert "width:100%" in sr._coverage_cell(pd.Series({"coverage_both": 1.35}))
    enc = "camera_a/overlay_play%231%3Fa%252.mp4"
    assert sr._media_url("camera_a", "overlay_play#1?a%2.mp4") == enc
    s21 = tmp_path / "1021"
    (make_report_camera(s21, "camera_a", 0.9) / "overlay_play#1 a%2.mp4").write_bytes(
        b""
    )
    assert "camera_a/overlay_play%231%20a%252.mp4" in sr.render_report_html(
        s21, sr.collect_session_rows(s21)
    )

    s23 = tmp_path / "1023"
    _write_split_session(s23)
    calls = {"collect": 0, "csv": 0}
    oc, or_ = sr.collect_session_rows, sr._read_csv

    def _spy_c(*a: Any, **kw: Any) -> Any:
        calls["collect"] += 1
        return oc(*a, **kw)

    def _spy_r(*a: Any, **kw: Any) -> Any:
        calls["csv"] += 1
        return or_(*a, **kw)

    monkeypatch.setattr(sr, "collect_session_rows", _spy_c)
    monkeypatch.setattr(sr, "_read_csv", _spy_r)
    sr.write_session_outputs(s23)
    assert calls == {"collect": 1, "csv": 3}

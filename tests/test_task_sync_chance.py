"""Task-level chance for movement synchrony.

A task split into pieces pools the windows of all pieces, so its chance level
is computed once over the whole task: the same real windows, with the child's
movement shifted across all pieces. Before, the task chance was the pieces'
chance levels averaged, and it was left missing when any piece was too short
for its own (1019 B grocery, 1020 B storybook), although the task was usable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gaze_analysis.config import SessionBlock
from video_analysis.pose_metrics import (
    MIN_SYNC_WINDOWS,
    TASK_SYNC_CHANCE_CSV,
    compute_per_block_metrics,
    compute_task_sync_chance,
    save_task_sync_chance,
    task_name,
)


def _body_pose(ts: np.ndarray, parent_dx: np.ndarray, child_dx: np.ndarray):
    """17 confident keypoints per person, each moving by the person's dx."""
    rows = []
    for i, t in enumerate(ts):
        fidx = int(round(t * 5))
        for tid, dx in ((0, parent_dx[i]), (1, child_dx[i])):
            for k in range(17):
                rows.append(
                    {
                        "frame_idx": fidx,
                        "timestamp_s": float(t),
                        "track_id": tid,
                        "track_label": f"person_{tid:02d}",
                        "keypoint_name": f"kp_{k:03d}",
                        "x_m": 100.0 * tid + 5.0 * k + dx,
                        "y_m": 200.0 + 3.0 * k,
                        "z_m": 0.0,
                        "keypoint_confidence": 0.9,
                    }
                )
    return pd.DataFrame(rows)


def _session_pose(seconds: float = 400.0) -> pd.DataFrame:
    ts = np.round(np.arange(0, seconds, 0.2), 6)
    rng = np.random.default_rng(5)
    shared = np.cumsum(rng.normal(0, 4, len(ts)))
    own = np.cumsum(rng.normal(0, 4, len(ts)))
    return _body_pose(ts, shared, 0.6 * shared + 0.4 * own)


BLOCKS = [
    SessionBlock(name="grocery_part1", start_s=0.0, end_s=150.0),
    # 40 s: three 20 s windows, but too short for three chance shifts.
    SessionBlock(name="grocery_part2", start_s=160.0, end_s=200.0),
    SessionBlock(name="storybook", start_s=220.0, end_s=399.0),
]


def _results():
    return compute_per_block_metrics(_session_pose(), BLOCKS, parent_id=0, child_id=1)


def test_task_name_strips_part_suffix() -> None:
    assert task_name("grocery_part2") == "grocery"
    assert task_name("storybook") == "storybook"


def test_short_piece_has_windows_but_no_chance_of_its_own() -> None:
    stats = {s["block"]: s for s in _results()["block_stats"]}

    assert stats["grocery_part2"]["sync_n_windows"] > 0
    assert "sync_chance_mean" not in stats["grocery_part2"]
    assert "sync_chance_mean" in stats["grocery_part1"]


def test_task_chance_covers_a_piece_too_short_for_its_own() -> None:
    results = _results()
    table = results["task_sync_chance"].set_index("task")
    sync = results["sync_df"]

    g = table.loc["grocery"]
    assert g["parts"] == "grocery_part1;grocery_part2"
    # Exactly the pooled windows of both pieces.
    assert g["sync_n_windows"] == int(sync["block"].str.startswith("grocery").sum())
    assert g["sync_n_windows"] >= MIN_SYNC_WINDOWS
    assert np.isfinite(g["sync_chance_mean"])
    assert g["sync_chance_n_shifts"] >= 3


def test_single_piece_task_chance_equals_the_piece_chance() -> None:
    results = _results()
    piece = {s["block"]: s for s in results["block_stats"]}["storybook"]
    task = results["task_sync_chance"].set_index("task").loc["storybook"]

    assert task["sync_chance_mean"] == piece["sync_chance_mean"]
    assert task["sync_chance_n_shifts"] == piece["sync_chance_n_shifts"]


def test_adjacent_pieces_with_different_windows_get_no_task_chance() -> None:
    # Touching pieces would merge into one run, so the task windows would
    # differ from the pieces' windows; never pair a chance with other windows.
    blocks = [
        SessionBlock(name="play_part1", start_s=0.0, end_s=100.0),
        SessionBlock(name="play_part2", start_s=100.2, end_s=200.0),
    ]
    results = compute_per_block_metrics(
        _session_pose(220.0), blocks, parent_id=0, child_id=1
    )
    table = compute_task_sync_chance(
        _session_pose(220.0), blocks, results["sync_df"], parent_id=0, child_id=1
    ).set_index("task")

    assert pd.isna(table.loc["play", "sync_chance_mean"])


def test_save_task_sync_chance_writes_header_when_empty(tmp_path: Path) -> None:
    save_task_sync_chance(tmp_path, pd.DataFrame())

    written = pd.read_csv(tmp_path / TASK_SYNC_CHANCE_CSV)
    assert written.empty
    assert {"task", "parts", "sync_chance_mean"} <= set(written.columns)


# --- task table -----------------------------------------------------------------


def _write_camera(session: Path, with_task_file: bool, parts: str | None = None):
    """grocery in two parts; part2 has windows but no chance of its own."""
    cam = session / "camera_b"
    cam.mkdir(parents=True)
    blocks = [
        ("grocery_part1", 0.0, 150.0, 0.30, 0.05, 12),
        ("grocery_part2", 160.0, 200.0, 0.10, None, 3),
    ]
    summary = []
    for name, start, end, sync, chance, n_win in blocks:
        row = {
            "block": name,
            "block_start_s": start,
            "block_end_s": end,
            "block_frames": 100,
            "frames_with_both": 90,
            "coverage_both": 0.9,
            "valid_seconds_both": 150.0,
            "sync_mean": sync,
            "sync_n_windows": n_win,
        }
        if chance is not None:
            row["sync_chance_mean"] = chance
            row["sync_minus_chance"] = sync - chance
        summary.append(row)
    (cam / "pose_metrics_summary.json").write_text(json.dumps(summary), "utf-8")
    windows = []
    for name, _s, _e, sync, _c, n_win in blocks:
        windows += [{"block": name, "sync_r": sync, "segment_id": 0}] * n_win
    pd.DataFrame(windows).assign(window_start_s=0.0, window_end_s=20.0).to_csv(
        cam / "pose_metrics_sync.csv", index=False
    )
    if with_task_file:
        pd.DataFrame(
            [
                {
                    "task": "grocery",
                    "parts": parts or "grocery_part1;grocery_part2",
                    "sync_n_windows": 15,
                    "sync_chance_mean": 0.02,
                    "sync_chance_sd": 0.03,
                    "sync_chance_n_shifts": 10,
                }
            ]
        ).to_csv(cam / TASK_SYNC_CHANCE_CSV, index=False)


def test_task_table_uses_task_chance_when_a_piece_has_none(tmp_path: Path) -> None:
    from video_analysis.session_report import collect_task_rows

    session = tmp_path / "1019v4"
    _write_camera(session, with_task_file=True)

    g = collect_task_rows(session).set_index("task").loc["grocery"]

    sync_mean = (12 * 0.30 + 3 * 0.10) / 15
    assert abs(g["sync_mean"] - sync_mean) < 1e-9
    assert g["sync_chance_mean"] == 0.02
    assert abs(g["sync_minus_chance"] - (sync_mean - 0.02)) < 1e-9
    assert g["sync_chance_n_shifts"] == 10
    assert g["quality_verdict"] == "usable"


def test_task_table_ignores_a_task_chance_for_other_pieces(tmp_path: Path) -> None:
    # A stale file whose pieces or window count no longer match is not used.
    from video_analysis.session_report import collect_task_rows

    session = tmp_path / "1019v4"
    _write_camera(session, with_task_file=True, parts="grocery_part1")

    g = collect_task_rows(session).set_index("task").loc["grocery"]

    assert pd.isna(g["sync_chance_mean"])
    assert pd.isna(g["sync_minus_chance"])


def test_task_table_without_task_file_keeps_the_earlier_rule(tmp_path: Path) -> None:
    from video_analysis.session_report import collect_task_rows

    session = tmp_path / "1019v4"
    _write_camera(session, with_task_file=False)

    g = collect_task_rows(session).set_index("task").loc["grocery"]

    assert pd.isna(g["sync_chance_mean"])


def test_end_to_end_usable_task_has_a_chance_level(tmp_path: Path) -> None:
    """Pose metrics then task table: the usable split task gets its chance."""
    from video_analysis.pose_metrics import save_sync_outputs
    from video_analysis.session_report import collect_task_rows

    results = _results()
    cam = tmp_path / "1020v4" / "camera_b"
    cam.mkdir(parents=True)
    stats = results["block_stats"]
    for row in stats:
        block = next(b for b in BLOCKS if b.name == row["block"])
        row.update(block_start_s=block.start_s, block_end_s=block.end_s)
    (cam / "pose_metrics_summary.json").write_text(json.dumps(stats), "utf-8")
    save_sync_outputs(cam, results["sync_df"], stats, BLOCKS)
    save_task_sync_chance(cam, results["task_sync_chance"])

    tasks = collect_task_rows(tmp_path / "1020v4").set_index("task")

    for task in ("grocery", "storybook"):
        row = tasks.loc[task]
        if row["sync_n_windows"] >= MIN_SYNC_WINDOWS:
            assert np.isfinite(row["sync_chance_mean"]), task
            assert (
                abs(
                    row["sync_minus_chance"]
                    - (row["sync_mean"] - row["sync_chance_mean"])
                )
                < 1e-9
            )

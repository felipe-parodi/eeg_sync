"""Tests for gaze_analysis config, head bounding boxes, and frame lookup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gaze_analysis._runner import resolve_frame_paths
from gaze_analysis.config import (
    filter_by_time_range,
    filter_heatmaps_by_time_range,
    frame_image_size,
    load_session_config,
    resolve_time_range,
)
from gaze_analysis.gazelle_runner import _find_frame_paths, subsample_frame_indices
from gaze_analysis.head_bbox import extract_head_bboxes
from tests.factories import make_camera_dir, make_tracks_df

_W, _H = 854, 480
_POSE_COLS = (
    "frame_idx timestamp_s track_id track_label keypoint_name "
    "x_m y_m z_m keypoint_confidence"
).split()
_TRK_COLS = "frame_idx timestamp_s track_id bbox_x1 bbox_y1 bbox_x2 bbox_y2".split()


def _write_config(
    tmp_path: Path, overrides: dict[str, Any] | None = None, drop: tuple[str, ...] = ()
) -> Path:
    cfg: dict[str, Any] = {
        "session_id": "P001c",
        "output_dir": "video_inference/output/enhanced_5fps",
        "image_width": _W,
        "image_height": _H,
        "frame_rate": 5.0,
        "camera_mappings": [
            {"camera_id": cid, "parent_track_id": 0, "child_track_id": 1}
            for cid in ("camera_a", "camera_b")
        ],
        "session_blocks": [
            dict(zip(("name", "start_s", "end_s", "color"), blk))
            for blk in (
                ("grocery_free_play", 806, 1420, "green"),
                ("synchrony_intervention", 1676, 1725, "orange"),
                ("storybook_reading", 1762, 2226, "blue"),
            )
        ],
    }
    if overrides:
        cfg.update(overrides)
    for k in drop:
        cfg.pop(k, None)
    path = tmp_path / "session_config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _kp_pose(
    kps: dict[str, tuple[float, float, float]],
    tid: int = 0,
    fidx: int = 0,
    ts: float = 0.0,
) -> pd.DataFrame:
    rows = [
        (fidx, ts, tid, f"person_{tid:02d}", k, x, y, 0.0, c)
        for k, (x, y, c) in kps.items()
    ]
    return pd.DataFrame(rows, columns=_POSE_COLS)


def _track(
    tid: int = 0,
    bbox: tuple[float, float, float, float] = (100, 50, 300, 400),
    fidx: int = 0,
    ts: float = 0.0,
) -> pd.DataFrame:
    return make_tracks_df(
        timestamps=[ts], frame_indices=[fidx], tracks=[{"track_id": tid, "bbox": bbox}]
    )


def _write_frames(tmp_path: Path, ts_list: list[float], extra: str = "") -> None:
    frames = tmp_path / "frames"
    frames.mkdir(parents=True)
    hdr = "frame_idx,timestamp_s,image_name" + (
        ",window_name,window_start_s,window_end_s" if extra else ""
    )
    rows = [hdr]
    for i, t in enumerate(ts_list):
        name = f"frame_{i + 1:06d}.jpg"
        (frames / name).write_bytes(b"")
        rows.append(f"{i},{t:.6f},{name}" + (f",{extra}" if extra else ""))
    (frames / "frame_index.csv").write_text("\n".join(rows), encoding="utf-8")


# ---- Session Config & Time-Range Filtering ----


def test_load_session_config_fields_and_default_fps(tmp_path: Path) -> None:
    cfg = load_session_config(_write_config(tmp_path))
    assert (cfg.session_id, cfg.image_width, cfg.image_height, cfg.frame_rate) == (
        "P001c",
        _W,
        _H,
        5.0,
    )
    assert len(cfg.camera_mappings) == 2 and len(cfg.session_blocks) == 3
    cam = cfg.camera_mappings[0]
    assert (cam.camera_id, cam.parent_track_id, cam.child_track_id) == (
        "camera_a",
        0,
        1,
    )
    blk = cfg.session_blocks[0]
    assert (blk.name, blk.start_s, blk.end_s, blk.color) == (
        "grocery_free_play",
        806,
        1420,
        "green",
    )
    assert (
        load_session_config(_write_config(tmp_path, drop=("frame_rate",))).frame_rate
        == 5.0
    )


_BAD_BLK = [{"name": "bad", "start_s": 100, "end_s": 50, "color": "red"}]
_DUP_CAM = [{"camera_id": "camera_a", "parent_track_id": 0, "child_track_id": 0}]
_BAD_CAM_BLK = {"camera_b": [{"name": "b", "start_s": 200, "end_s": 100}]}


@pytest.mark.parametrize(
    "overrides, drop, match",
    [
        (None, ("session_id",), "session_id"),
        (None, ("camera_mappings",), "camera_mappings"),
        ({"camera_mappings": []}, (), "camera_mappings"),
        ({"session_blocks": _BAD_BLK}, (), "start_s.*end_s"),
        ({"camera_mappings": _DUP_CAM}, (), "parent_track_id.*child_track_id"),
        ({"session_blocks_by_camera": _BAD_CAM_BLK}, (), "start_s.*end_s"),
        ({"image_width": 0}, (), "image_width"),
    ],
)
def test_load_session_config_validation_errors(
    tmp_path: Path, overrides: dict[str, Any] | None, drop: tuple[str, ...], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_session_config(_write_config(tmp_path, overrides=overrides, drop=drop))


def test_nonexistent_config_and_lookups(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_session_config(tmp_path / "nope.json")
    cfg = load_session_config(_write_config(tmp_path))
    assert cfg.get_camera_mapping("camera_b").camera_id == "camera_b"
    with pytest.raises(KeyError):
        cfg.get_camera_mapping("camera_z")
    blk = cfg.get_session_block("storybook_reading")
    assert (blk.start_s, blk.end_s) == (1762, 2226)
    with pytest.raises(KeyError, match="nope"):
        cfg.get_session_block("nope")


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"start_s": 600.0, "end_s": 1200.0}, (600.0, 1200.0)),
        ({}, (0.0, float("inf"))),
        ({"start_s": 600.0}, (600.0, float("inf"))),
        (
            {"start_s": 0.0, "end_s": 9999.0, "time_block": "grocery_free_play"},
            (806, 1420),
        ),
    ],
)
def test_resolve_time_range(
    tmp_path: Path, kwargs: dict[str, Any], expected: tuple[float, float]
) -> None:
    assert (
        resolve_time_range(load_session_config(_write_config(tmp_path)), **kwargs)
        == expected
    )


def test_resolve_time_range_unknown_and_per_camera_blocks(tmp_path: Path) -> None:
    shared = load_session_config(_write_config(tmp_path))
    assert shared.blocks_for_camera("camera_b") == shared.session_blocks
    with pytest.raises(KeyError):
        resolve_time_range(shared, time_block="nope")

    by_cam = {
        "camera_a": [{"name": "grocery", "start_s": 100.0, "end_s": 200.0}],
        "camera_b": [{"name": "grocery", "start_s": 145.0, "end_s": 245.0}],
    }
    cfg = load_session_config(
        _write_config(
            tmp_path,
            {
                "session_blocks": by_cam["camera_a"] + by_cam["camera_b"],
                "session_blocks_by_camera": by_cam,
            },
        )
    )
    assert [(b.name, b.start_s) for b in cfg.blocks_for_camera("camera_a")] == [
        ("grocery", 100.0)
    ]
    assert [(b.name, b.start_s) for b in cfg.blocks_for_camera("camera_b")] == [
        ("grocery", 145.0)
    ]
    assert resolve_time_range(cfg, time_block="grocery", camera_id="camera_a") == (
        100.0,
        200.0,
    )
    assert resolve_time_range(cfg, time_block="grocery", camera_id="camera_b") == (
        145.0,
        245.0,
    )


@pytest.mark.parametrize(
    "ts, start, end, expected",
    [
        ([1.0, 5.0, 10.0, 15.0, 20.0], 5.0, 15.0, [5.0, 10.0, 15.0]),
        ([1.0, 5.0, 10.0], 0.0, float("inf"), [1.0, 5.0, 10.0]),
        ([1.0, 2.0, 3.0], 100.0, 200.0, []),
    ],
)
def test_filter_by_time_range(
    ts: list[float], start: float, end: float, expected: list[float]
) -> None:
    df = pd.DataFrame({"timestamp_s": ts, "v": range(len(ts))})
    assert list(filter_by_time_range(df, start, end)["timestamp_s"]) == expected


@pytest.mark.parametrize(
    "start, end, n_exp, pfx",
    [(0.5, 2.0, 2, "f000005"), (0.0, float("inf"), 4, "f00000")],
)
def test_filter_heatmaps_by_time_range(
    start: float, end: float, n_exp: int, pfx: str
) -> None:
    hms = np.random.default_rng(0).random((4, 64, 64), dtype=np.float32)
    keys = ["f000000_t0", "f000000_t1", "f000005_t0", "f000005_t1"]
    _, out = filter_heatmaps_by_time_range(hms, keys, {0: 0.0, 5: 1.0}, start, end)
    assert len(out) == n_exp and all(k.startswith(pfx) for k in out)


def test_filter_heatmaps_empty_preserves_shape_and_dtype() -> None:
    hms = np.ones((2, 64, 64), dtype=np.float16)
    out_hm, out_k = filter_heatmaps_by_time_range(
        hms, ["f000000_t0", "f000001_t0"], {0: 5.0}, -2.0, 0.0
    )
    assert out_hm.shape == (0, 64, 64) and out_hm.dtype == np.float16 and out_k == []


# ---- Head Bounding Boxes ----


def test_head_bbox_from_keypoints_padding_and_columns() -> None:
    kps = {
        "kp_000": (200, 100, 0.9),
        "kp_001": (190, 90, 0.85),
        "kp_002": (210, 90, 0.88),
        "kp_003": (175, 100, 0.7),
        "kp_004": (225, 100, 0.75),
        "kp_005": (200, 200, 0.9),
        "kp_006": (200, 200, 0.9),
    }
    res = extract_head_bboxes(_kp_pose(kps), _track(), _W, _H)
    assert len(res) == 1
    assert {
        "frame_idx",
        "timestamp_s",
        "track_id",
        "head_x1",
        "head_y1",
        "head_x2",
        "head_y2",
        "head_source",
    } <= set(res.columns)
    r = res.iloc[0]
    assert r["head_x1"] < 175 / _W and r["head_y1"] < 90 / _H
    assert r["head_x2"] > 225 / _W and r["head_y2"] > 100 / _H
    assert all(0.0 <= r[c] <= 1.0 for c in ("head_x1", "head_y1", "head_x2", "head_y2"))


def test_head_bbox_fallback_clamping_and_anatomy() -> None:
    low = {
        "kp_000": (200, 100, 0.1),
        "kp_001": (190, 90, 0.05),
        "kp_002": (210, 90, 0.08),
        "kp_005": (200, 200, 0.9),
    }
    fb = extract_head_bboxes(
        _kp_pose(low), _track(bbox=(100, 50, 300, 400)), _W, _H
    ).iloc[0]
    assert (
        fb["head_source"] == "body_bbox_fallback"
        and abs(fb["head_y2"] - 155.0 / _H) < 0.01
    )

    edge = {"kp_000": (5, 5, 0.9), "kp_001": (2, 2, 0.85), "kp_002": (8, 2, 0.88)}
    cl = extract_head_bboxes(_kp_pose(edge), _track(bbox=(0, 0, 50, 50)), _W, _H).iloc[
        0
    ]
    assert cl["head_x1"] >= 0.0 and cl["head_y1"] >= 0.0

    sq = extract_head_bboxes(
        _kp_pose(
            {
                "kp_003": (175, 100, 0.9),
                "kp_004": (225, 100, 0.9),
                "kp_001": (190, 90, 0.9),
            }
        ),
        _track(),
        _W,
        _H,
    ).iloc[0]
    assert (
        abs((sq["head_x2"] - sq["head_x1"]) * _W - (sq["head_y2"] - sq["head_y1"]) * _H)
        < 1e-6
    )

    wide = extract_head_bboxes(
        _kp_pose({"kp_000": (200, 100, 0.05)}), _track(bbox=(100, 50, 500, 350)), _W, _H
    ).iloc[0]
    assert (wide["head_x2"] - wide["head_x1"]) * _W < 150.0
    assert abs(((wide["head_x1"] + wide["head_x2"]) * 0.5 * _W) - 300.0) < 1e-6


def test_head_bbox_multiple_people_and_frames() -> None:
    ka = {
        "kp_000": (200, 100, 0.9),
        "kp_001": (190, 90, 0.85),
        "kp_002": (210, 90, 0.88),
    }
    kb = {
        "kp_000": (500, 120, 0.9),
        "kp_001": (490, 110, 0.85),
        "kp_002": (510, 110, 0.88),
    }
    res_p = extract_head_bboxes(
        pd.concat([_kp_pose(ka, 0), _kp_pose(kb, 1)], ignore_index=True),
        pd.concat(
            [_track(0, (100, 50, 300, 400)), _track(1, (400, 50, 600, 400))],
            ignore_index=True,
        ),
        _W,
        _H,
    )
    assert len(res_p) == 2 and set(res_p["track_id"]) == {0, 1}

    pose_f = pd.concat(
        [
            _kp_pose({**ka, "kp_000": (200 + f * 10, 100, 0.9)}, 0, f, f * 0.2)
            for f in range(2)
        ],
        ignore_index=True,
    )
    trk_f = pd.concat(
        [_track(0, fidx=f, ts=f * 0.2) for f in range(2)], ignore_index=True
    )
    assert list(extract_head_bboxes(pose_f, trk_f, _W, _H)["frame_idx"]) == [0, 1]


@pytest.mark.parametrize(
    "kps",
    [
        {},
        {"kp_000": (200.0, 100.0, 0.05)},
        {"kp_000": (float("nan"), 100.0, 0.9), "kp_001": (200.0, 100.0, 0.9)},
        {"kp_000": (1200.0, 100.0, 0.9), "kp_001": (1250.0, 110.0, 0.9)},
    ],
)
def test_head_bbox_empty_nan_and_out_of_frame_preserve_schema(
    kps: dict[str, tuple[float, float, float]],
) -> None:
    pose = _kp_pose(kps) if kps else pd.DataFrame(columns=_POSE_COLS)
    res = extract_head_bboxes(pose, pd.DataFrame(columns=_TRK_COLS), _W, _H)
    assert res.empty and {"frame_idx", "track_id", "head_x1", "head_source"} <= set(
        res.columns
    )


# ---- Frame Lookup & Image Size ----


def test_find_and_resolve_frame_paths_and_subsampling(tmp_path: Path) -> None:
    d1, d2 = tmp_path / "grid", tmp_path / "raw"
    _write_frames(d1, [880.0, 880.0 + 1 / 6, 900.0], extra="grocery,880,1523")
    paths = _find_frame_paths(d1, frame_rate=6.0)
    expected = ["frame_000001.jpg", "frame_000002.jpg", "frame_000003.jpg"]
    assert [paths[k].name for k in (5280, 5281, 5400)] == expected and 1 not in paths

    frames = list(range(5280, 5300))
    assert subsample_frame_indices(frames, 6.0, 3.0) == list(range(5280, 5300, 2))
    assert subsample_frame_indices(frames, 6.0, 0.0) == frames
    assert subsample_frame_indices(frames, 6.0, 12.0) == frames

    _write_frames(d2, [880.0, 880.2, 900.0])
    head_df = pd.DataFrame(
        {"frame_idx": [0, 1, 2], "timestamp_s": [880.0, 880.2000001, 900.0]}
    )
    resolved = resolve_frame_paths(d2, head_df, frame_rate=6.0)
    assert [resolved[i].name for i in range(3)] == expected


def test_frame_image_size_reads_actual_frames(tmp_path: Path) -> None:
    cam_dir = make_camera_dir(
        tmp_path, n_frames=1, image_size=(960, 540), with_jpegs=True
    )
    assert frame_image_size(cam_dir, fallback=(_W, _H)) == (960, 540)
    assert frame_image_size(tmp_path / "missing", fallback=(_W, _H)) == (_W, _H)

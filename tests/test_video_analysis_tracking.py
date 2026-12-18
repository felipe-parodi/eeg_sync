"""Tests for track filtering, annotation/correction, and anchor frame selection."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from tests.factories import make_camera_dir, make_tracks_df
from video_analysis import anchor_frames as af
from video_analysis import track_annotator as ta
from video_analysis import track_correction as tc
from video_analysis import track_filter as tf
from video_analysis.track_filter import AnchorAnnotation, BlockDef, TrackFilterConfig

ROOT_DIR = Path(__file__).resolve().parents[1]


def _tracks(**kw: Any) -> pd.DataFrame:
    return make_tracks_df(**kw).rename(columns={"bbox_confidence": "track_confidence"})


def _sq(sz: float, o: float = 100.0) -> tuple[float, float, float, float]:
    return (o, o, o + sz, o + sz)


def _filter_df(
    n: int = 100, specs: list[tuple[int, int, int, float]] | None = None
) -> pd.DataFrame:
    specs = specs or [(0, 0, n, 200.0), (1, 0, n, 100.0), (2, 30, 50, 150.0)]
    tr = [
        {
            "track_id": tid,
            "track_label": f"person_{tid:02d}",
            "frames": range(sf, ef),
            "bbox": _sq(sz),
        }
        for tid, sf, ef, sz in specs
    ]
    return _tracks(n_frames=n, fps=30.0, tracks=tr)


def _swap_df(
    n: int = 300,
    xover: int = 150,
    pid: int = 10,
    cid: int = 20,
    psz: float = 220.0,
    csz: float = 90.0,
    incl: bool = False,
) -> pd.DataFrame:
    def _pre(f: int) -> bool:
        return f <= xover if incl else f < xover

    tr = [
        {"track_id": pid, "bbox_fn": lambda f: _sq(psz if _pre(f) else csz)},
        {"track_id": cid, "bbox_fn": lambda f: _sq(csz if _pre(f) else psz)},
    ]
    return _tracks(n_frames=n, fps=30.0, tracks=tr)


def _pair_df(
    n: int = 240, fps: float = 8.0, ov: tuple[int, int] | None = None
) -> pd.DataFrame:
    def _in(f: int) -> bool:
        return ov is not None and ov[0] <= f <= ov[1]

    b1 = ((100.0, 100.0, 200.0, 200.0), (0.0, 0.0, 100.0, 100.0))
    b2 = ((110.0, 110.0, 205.0, 205.0), (300.0, 0.0, 400.0, 100.0))
    tr = [
        {
            "track_id": 1,
            "track_label": "p1",
            "bbox_fn": lambda f: b1[0 if _in(f) else 1],
        },
        {
            "track_id": 2,
            "track_label": "p2",
            "bbox_fn": lambda f: b2[0 if _in(f) else 1],
        },
    ]
    return _tracks(n_frames=n, fps=fps, tracks=tr)


def _run_filter(
    tmp_path: Path,
    df: pd.DataFrame,
    blocks: list[BlockDef],
    *,
    pose_df: pd.DataFrame | None = None,
    n_keep: int = 2,
    **kw: Any,
) -> tuple[dict[str, Any], Path]:
    cam = tmp_path / "session" / "camera_a"
    cam.mkdir(parents=True, exist_ok=True)
    df.to_csv(cam / "tracks_2d.csv", index=False)
    if pose_df is not None:
        pose_df.to_csv(cam / "pose_3d.csv", index=False)
    cfg = TrackFilterConfig(
        session_dir=str(tmp_path / "session"),
        camera="camera_a",
        blocks=blocks,
        source_fps=30.0,
        n_keep=n_keep,
        **kw,
    )
    return tf.filter_tracks(cfg), cam


# --- Track filtering ---


def test_identify_top_tracks_and_parse_blocks_string() -> None:
    df = _filter_df(100)
    res = tf.identify_top_tracks(df, 0, 99, n_keep=2)
    assert [(r[0], r[1]) for r in res] == [(0, "parent"), (1, "child")]
    assert 2 not in [r[0] for r in res]
    assert tf.identify_top_tracks(df, 200, 300, n_keep=2) == []

    df2 = _filter_df(50, [(5, 0, 50, 300.0), (7, 0, 50, 80.0)])
    assert [(r[0], r[1]) for r in tf.identify_top_tracks(df2, 0, 49, n_keep=2)] == [
        (5, "parent"),
        (7, "child"),
    ]

    blks = tf.parse_blocks_string(
        "grocery,13:26,23:40;synchrony,27:56,28:45;storybook,29:22,37:06"
    )
    assert len(blks) == 3
    assert (blks[0].name, blks[0].start_time) == ("grocery", "13:26")
    assert (blks[2].name, blks[2].end_time) == ("storybook", "37:06")
    with pytest.raises(ValueError):
        tf.parse_blocks_string("bad_format")


def test_filter_tracks_integration_windows_and_half_open(tmp_path: Path) -> None:
    s0, cam0 = _run_filter(
        tmp_path / "i", _filter_df(100), [BlockDef("test", "0:00", "0:03")]
    )
    ft0 = pd.read_csv(cam0 / "tracks_2d_filtered.csv")
    assert s0["total_rows"] > 0 and set(ft0["track_id"]) == {0, 1}
    assert set(ft0["track_label"]) == {"parent", "child"}

    tr2 = [
        {"track_id": 7, "bbox": (0.0, 0.0, 100.0, 200.0)},
        {"track_id": 9, "bbox": (0.0, 0.0, 80.0, 120.0)},
    ]
    seg = _tracks(timestamps=[100.0, 100.5, 200.0], frame_indices=[0, 1, 2], tracks=tr2)
    s1, cam1 = _run_filter(tmp_path / "s", seg, [BlockDef("fp", "1:40", "1:41")])
    ft1 = pd.read_csv(cam1 / "tracks_2d_filtered.csv")
    assert s1["total_rows"] == 4 and set(ft1["frame_idx"]) == {0, 1}
    assert set(ft1["timestamp_s"]) == {100.0, 100.5} and set(ft1["track_id"]) == {0, 1}

    adj = _tracks(
        timestamps=[10.0, 10.5, 11.0, 11.5], frame_indices=[0, 1, 2, 3], tracks=tr2
    )
    blks = [BlockDef("a", "0:10", "0:11"), BlockDef("b", "0:11", "0:12")]
    _, cam2 = _run_filter(tmp_path / "a", adj, blks)
    ft2 = pd.read_csv(cam2 / "tracks_2d_filtered.csv")
    assert ft2["timestamp_s"].tolist().count(11.0) == 2 and len(ft2) == 8


@pytest.mark.parametrize("with_pose", [False, True])
def test_filter_tracks_relink_swap_and_ratio_gate(
    tmp_path: Path, with_pose: bool
) -> None:
    df = _swap_df(n=300, xover=150)
    pose_df = None
    if with_pose:
        pose_df = pd.DataFrame(
            {
                "frame_idx": df["frame_idx"].astype(int),
                "timestamp_s": df["timestamp_s"].astype(float),
                "track_id": df["track_id"].astype(int),
                "kp_idx": 0,
                "x": df["bbox_x2"] - df["bbox_x1"],
                "y": 0.0,
                "z": 0.0,
                "confidence": 0.9,
            }
        )
    blk = [BlockDef("t", "0:00", "0:10")]
    s, cam = _run_filter(tmp_path / "sw", df, blk, pose_df=pose_df)
    assert s["blocks"][0]["relink_swaps"]
    ft = pd.read_csv(cam / "tracks_2d_filtered.csv")
    areas = (ft["bbox_x2"] - ft["bbox_x1"]) * (ft["bbox_y2"] - ft["bbox_y1"])
    assert areas[ft["track_id"] == 0].min() > areas[ft["track_id"] == 1].max()
    if with_pose:
        fp = pd.read_csv(cam / "pose_3d_filtered.csv")
        assert (
            fp.loc[fp["track_id"] == 0, "x"].min()
            > fp.loc[fp["track_id"] == 1, "x"].max()
        )
    else:
        weak = _swap_df(psz=110.0, csz=100.0)
        sw, _ = _run_filter(tmp_path / "wk", weak, blk)
        assert sw["blocks"][0]["relink_swaps"] == []


@pytest.mark.parametrize("use_global,exp", [(True, [1, 1]), (False, [1, 2])])
def test_global_anchors_consistency_opt_out_and_fallback(
    tmp_path: Path, use_global: bool, exp: list[int]
) -> None:
    tr = [
        {"track_id": 1, "bbox_fn": lambda f: _sq(200.0 if f < 150 else 60.0, 0.0)},
        {"track_id": 2, "bbox_fn": lambda f: _sq(100.0 if f < 150 else 130.0, 0.0)},
    ]
    blks = [BlockDef("a", "0:00", "0:05"), BlockDef("b", "0:05", "0:10")]
    s, _ = _run_filter(
        tmp_path / "g",
        _tracks(n_frames=300, fps=30.0, tracks=tr),
        blks,
        use_global_role_anchors=use_global,
    )
    parents = [
        next(t["original_id"] for t in b["tracks"] if t["new_id"] == 0)
        for b in s["blocks"]
    ]
    assert parents == exp
    if use_global:
        df1 = _filter_df(
            300, [(1, 0, 150, 200.0), (2, 0, 300, 100.0), (3, 150, 300, 80.0)]
        )
        sfb, _ = _run_filter(tmp_path / "fb", df1, blks)
        assert sorted(t["new_id"] for t in sfb["blocks"][1]["tracks"]) == [0, 1]


def test_user_anchors_override_skip_drop_roundtrip_and_partial(
    tmp_path: Path,
) -> None:
    sw = _swap_df(n=600, xover=300, pid=1, cid=2, psz=80.0, csz=150.0, incl=True)
    a1 = AnchorAnnotation(frame_idx=150, parent_track_id=1, child_track_id=2)
    a2 = AnchorAnnotation(frame_idx=450, parent_track_id=2, child_track_id=1)
    s, cam = _run_filter(
        tmp_path / "ov", sw, [BlockDef("t", "0:00", "0:20")], anchors=[a1, a2]
    )
    assert s["role_source"] == "user_anchors"
    ft = pd.read_csv(cam / "tracks_2d_filtered.csv")
    w = ft["bbox_x2"] - ft["bbox_x1"]
    assert (w[ft["track_id"] == 0] == 80.0).all()
    assert (w[ft["track_id"] == 1] == 150.0).all()

    askip = [
        AnchorAnnotation(frame_idx=100, parent_track_id=1, child_track_id=2),
        AnchorAnnotation(frame_idx=300, skipped=True),
        a2,
    ]
    ss, _ = _run_filter(
        tmp_path / "sk", sw, [BlockDef("t", "0:00", "0:20")], anchors=askip
    )
    assert ss["role_source"] == "user_anchors"
    assert (ss["anchors_used"], ss["anchors_total"]) == (2, 3)

    unk = _filter_df(
        200,
        [
            (1, 0, 100, 100.0),
            (2, 0, 100, 100.0),
            (7, 100, 200, 100.0),
            (9, 100, 200, 100.0),
        ],
    )
    a50 = [AnchorAnnotation(frame_idx=50, parent_track_id=1, child_track_id=2)]
    _, ucam = _run_filter(
        tmp_path / "uk", unk, [BlockDef("t", "0:00", "0:10")], anchors=a50
    )
    uf = pd.read_csv(ucam / "tracks_2d_filtered.csv")
    assert (
        len(uf[uf["frame_idx"] < 100]) == 200 and len(uf[uf["frame_idx"] >= 100]) == 0
    )

    ap = tmp_path / "anchors.json"
    raw = [
        {"frame_idx": 10, "parent_track_id": 4, "child_track_id": 7},
        {"frame_idx": 100, "skipped": True},
        {"frame_idx": 200, "parent_track_id": 4, "child_track_id": 7, "skipped": False},
    ]
    ap.write_text(json.dumps(raw), encoding="utf-8")
    assert tf.parse_anchors_file(ap) == [
        AnchorAnnotation(frame_idx=10, parent_track_id=4, child_track_id=7),
        AnchorAnnotation(frame_idx=100, skipped=True),
        AnchorAnnotation(frame_idx=200, parent_track_id=4, child_track_id=7),
    ]

    # Partial anchor (child_track_id=None) must not wipe rows; n_keep=3 labels all 3.
    ap_part = [AnchorAnnotation(frame_idx=10, parent_track_id=0, child_track_id=None)]
    sp, pcam = _run_filter(
        tmp_path / "pt",
        _filter_df(100),
        [BlockDef("b", "0:00", "0:03")],
        n_keep=3,
        anchors=ap_part,
    )
    fp = pd.read_csv(pcam / "tracks_2d_filtered.csv")
    assert sp["total_rows"] > 0 and fp["track_label"].notna().all()
    assert set(fp["track_label"]) == {"parent", "child", "person_02"}


# --- Track annotator & correction ---


def _bd(x1: float, y1: float, x2: float, y2: float) -> dict[str, float]:
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


@pytest.mark.parametrize(
    "txt,exp_s,b1,b2,exp_iou",
    [
        ("13:26", 806.0, (0, 0, 100, 100), (0, 0, 100, 100), 1.0),
        ("0:00", 0.0, (0, 0, 50, 50), (100, 100, 200, 200), 0.0),
        ("1:00:00", 3600.0, (0, 0, 100, 100), (50, 50, 150, 150), 2500.0 / 17500.0),
    ],
)
def test_annotator_time_iou_and_point_helpers(
    txt: str, exp_s: float, b1: tuple[float, ...], b2: tuple[float, ...], exp_iou: float
) -> None:
    assert ta._parse_time(txt) == pytest.approx(exp_s)
    assert ta._format_time(806.0) == "13:26.00"
    assert ta.bbox_iou_dict(_bd(*b1), _bd(*b2)) == pytest.approx(exp_iou)
    box = _bd(100.0, 100.0, 200.0, 200.0)
    assert ta._point_in_bbox(150, 150, box, 1.0) is True
    assert ta._point_in_bbox(50, 50, box, 1.0) is False
    assert ta._point_in_bbox(75, 75, box, 0.5) is True


def test_load_tracks_bboxes_and_corrections_roundtrip(tmp_path: Path) -> None:
    csv_p = tmp_path / "tracks_2d.csv"
    tr = [
        {"track_id": 0, "bbox": (100.0, 100.0, 250.0, 400.0)},
        {"track_id": 1, "bbox": (300.0, 100.0, 450.0, 400.0)},
    ]
    _tracks(n_frames=10, fps=30.0, tracks=tr).to_csv(csv_p, index=False)
    sliced = ta.load_tracks(csv_p, start_frame=3, end_frame=7)
    assert sorted(sliced["frame_idx"].unique()) == [3, 4, 5, 6]
    assert [b["track_id"] for b in ta._bboxes_for_frame(ta.load_tracks(csv_p), 1)] == [
        0,
        1,
    ]
    with pytest.raises(FileNotFoundError):
        ta.load_tracks(tmp_path / "nonexistent.csv")

    # Role-label swap (parent <-> child).
    df = pd.DataFrame(
        {
            "frame_idx": [0, 0, 1, 1],
            "track_id": [0, 1, 0, 1],
            "track_label": ["parent", "child", "parent", "child"],
            "value": [10, 20, 30, 40],
        }
    )
    res = tc.apply_corrections(df, {0: {0: 1, 1: 0}})
    f0, f1 = res[res["frame_idx"] == 0], res[res["frame_idx"] == 1]
    assert list(f0["track_id"]) == [1, 0] and list(f0["track_label"]) == [
        "child",
        "parent",
    ]
    assert list(f1["track_id"]) == [0, 1] and list(f1["track_label"]) == [
        "parent",
        "child",
    ]

    # Generic person_XX label fallback (non-role labels).
    df_p = pd.DataFrame(
        {
            "frame_idx": [0, 0],
            "track_id": [0, 1],
            "track_label": ["person_00", "person_01"],
        }
    )
    res_p = tc.apply_corrections(df_p, {0: {0: 2}})
    assert list(res_p["track_id"]) == [2, 1]
    assert list(res_p["track_label"]) == ["person_02", "person_01"]

    # Reload preserves int keys at both outer and inner levels.
    jp = tmp_path / "track_corrections.json"
    jp.write_text(json.dumps({"5": {0: 1, 1: 0}, "100": {"0": 2, "2": 0}}))
    reloaded = tc.load_corrections(jp)
    assert reloaded == {5: {0: 1, 1: 0}, 100: {0: 2, 2: 0}}
    assert all(isinstance(k, int) for k in reloaded)
    assert all(isinstance(k, int) for k in reloaded[5])
    assert reloaded[5].get(0) == 1 and reloaded[5].get(1) == 0
    with pytest.raises(FileNotFoundError):
        tc.load_corrections(tmp_path / "missing.json")


def test_propagate_corrections_one_to_one_revert_and_nav(tmp_path: Path) -> None:
    csv_p = tmp_path / "tracks_2d.csv"
    tr = [
        {"track_id": 0, "bbox": (100.0, 100.0, 250.0, 400.0)},
        {"track_id": 1, "bbox": (300.0, 100.0, 450.0, 400.0)},
    ]
    _tracks(n_frames=10, fps=30.0, tracks=tr).to_csv(csv_p, index=False)
    df = ta.load_tracks(csv_p)
    idx = sorted(df["frame_idx"].unique())

    c1: dict[int, dict[int, int]] = {0: {0: 1, 1: 0}}
    ta.propagate_corrections(df, c1, 0, idx[:5], iou_threshold=0.3)
    assert all(f in c1 for f in (1, 2, 3, 4))

    c2: dict[int, dict[int, int]] = {0: {0: 1, 1: 0}, 5: {0: 0, 1: 1}}
    ta.propagate_corrections(df, c2, 0, idx, iou_threshold=0.3)
    assert 1 in c2 and 4 in c2 and c2[5] == {0: 0, 1: 1}

    ov_rows = [
        (0, 0, 0, 0, 100, 100),
        (0, 1, 20, 0, 120, 100),
        (1, 5, 5, 0, 105, 100),
        (1, 6, 35, 0, 135, 100),
    ]
    cols = "frame_idx track_id bbox_x1 bbox_y1 bbox_x2 bbox_y2".split()
    c3: dict[int, dict[int, int]] = {0: {0: 1, 1: 0}}
    ta.propagate_corrections(pd.DataFrame(ov_rows, columns=cols), c3, 0, [0, 1], 0.3)
    assert set(c3[1].values()) == {0, 1}

    c_rev: dict[int, dict[int, int]] = {0: {0: 1}}
    ta._apply_assignment(c_rev, 0, 0, 0)
    assert 0 not in c_rev
    st = ta._AnnotatorState(display_indices=list(range(20)), cursor=5)
    cfg = ta.TrackAnnotatorConfig(session_dir="x", display_fps=2.0)
    assert [ta._navigate(ord(k), st, cfg) for k in "DAWS"] == [6, 4, 7, 3]


@pytest.mark.parametrize("kind,exp", [("valid", 5.0), ("missing", 15.0), ("bad", 15.0)])
def test_read_source_fps_from_manifest(tmp_path: Path, kind: str, exp: float) -> None:
    cam = tmp_path / "camera_a"
    cam.mkdir()
    if kind == "valid":
        m = {"source_videos": [{"camera_id": "camera_a", "fps": 5.0}]}
        (cam / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    elif kind == "bad":
        (cam / "manifest.json").write_text("not json", encoding="utf-8")
    assert ta._read_source_fps_from_manifest(cam, default=15.0) == exp


@pytest.mark.parametrize("has_t,has_p", [(False, False), (True, True), (True, False)])
def test_apply_corrections_to_session(tmp_path: Path, has_t: bool, has_p: bool) -> None:
    cam = tmp_path / "camera_a"
    cam.mkdir()
    corr = cam / "track_corrections.json"
    corr.write_text(json.dumps({"0": {0: 1, 1: 0}}))
    if has_t:
        _tracks(n_frames=3, fps=30.0).to_csv(cam / "tracks_2d.csv", index=False)
    if has_p:
        pd.DataFrame(
            {"frame_idx": [0, 0, 1, 1], "track_id": [0, 1, 0, 1], "x": [0, 1, 2, 3]}
        ).to_csv(cam / "pose_3d.csv", index=False)
    if not has_t and not has_p:
        with pytest.raises(FileNotFoundError, match="Neither"):
            tc.apply_corrections_to_session(camera_dir=cam, corrections_path=corr)
        return
    s = tc.apply_corrections_to_session(camera_dir=cam, corrections_path=corr)
    assert ("tracks_output" in s) is has_t and ("pose_output" in s) is has_p
    assert (cam / "tracks_2d_corrected.csv").exists() is has_t
    assert (cam / "pose_3d_corrected.csv").exists() is has_p


# --- Anchor frame selection & extraction ---


def test_anchor_helpers_and_selection_rules() -> None:
    assert af._bbox_iou((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0
    assert af._bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    cols = "bbox_x1 bbox_y1 bbox_x2 bbox_y2".split()
    b_ok = pd.DataFrame([(0, 0, 10, 10), (50, 50, 60, 60)], columns=cols)
    b_ov = pd.DataFrame([(0, 0, 100, 100), (10, 10, 100, 100)], columns=cols)
    assert bool(af._frame_is_clear(b_ok, 0.3)) is True
    assert bool(af._frame_is_clear(b_ok.iloc[:1], 0.3)) is False
    assert bool(af._frame_is_clear(b_ov, 0.3)) is False

    df = _pair_df(240, 8.0)
    picks = af.select_anchor_frames(df, n_anchors=5, edge_margin_s=1.0)
    ts = [c.timestamp_s for c in picks]
    assert len(picks) == 5 and ts == sorted(ts) and ts[0] >= 1.0 and ts[-1] <= 29.0
    for c in picks:
        assert sorted(t["track_id"] for t in c.tracks) == [1, 2]
        assert all(len(t["bbox_xyxy"]) == 4 for t in c.tracks)

    ov = _pair_df(240, 8.0, ov=(80, 160))
    assert all(not (80 <= c.frame_idx <= 160) for c in af.select_anchor_frames(ov, 10))

    df2 = df.assign(
        frame_idx=df["frame_idx"] + 240, timestamp_s=df["timestamp_s"] + 600.0
    )
    gap = af.select_anchor_frames(pd.concat([df, df2], ignore_index=True), 10)
    assert len(gap) == 10 and len({c.frame_idx for c in gap}) == 10
    assert sum(c.timestamp_s < 300 for c in gap) == 5

    assert af.select_anchor_frames(pd.DataFrame(), n_anchors=10) == []
    assert len(af.select_anchor_frames(_pair_df(5, 8.0), 10, edge_margin_s=0.0)) <= 5
    dup = _tracks(
        timestamps=[5.0],
        tracks=[
            {"track_id": 1, "bbox": (0.0, 0.0, 50.0, 50.0)},
            {"track_id": 1, "bbox": (200.0, 0.0, 250.0, 50.0)},
        ],
    )
    assert af.select_anchor_frames(dup, n_anchors=2, edge_margin_s=0.0) == []

    ov960 = _pair_df(960, 8.0, ov=(800, 959))
    bp = af.select_anchor_frames(
        ov960, 10, blocks=[("a", 0.0, 99.9), ("b", 100.0, 120.0)]
    )
    assert sum(c.timestamp_s >= 100.0 for c in bp) >= 2
    assert len(bp) == 10 and len({c.frame_idx for c in bp}) == 10
    assert all(c.timestamp_s < 100.0 for c in af.select_anchor_frames(ov960, 10))

    b6 = [(f"p{i}", i * 20.0, i * 20.0 + 19.0) for i in range(6)]
    p6 = af.select_anchor_frames(_pair_df(960, 8.0), 10, blocks=b6)
    for name, lo, hi in b6:
        assert sum(lo <= c.timestamp_s <= hi for c in p6) >= 2, name


def test_extract_anchor_frames_mocked_and_existing_frames(tmp_path: Path) -> None:
    tcsv = tmp_path / "tracks_2d.csv"
    _pair_df(240, 8.0).to_csv(tcsv, index=False)
    out = tmp_path / "anchors"
    mod = "video_analysis.anchor_frames"
    with (
        patch(
            f"{mod}._extract_frame_at_time",
            side_effect=lambda _v, _t, p, _f: Path(p).write_bytes(b"\xff\xd8r"),
        ),
        patch(
            f"{mod}._draw_overlay",
            side_effect=lambda _r, _tr, p: Path(p).write_bytes(b"\xff\xd8o"),
        ),
    ):
        meta = af.extract_anchor_frames(tcsv, tmp_path / "fake.mp4", out, n_anchors=4)
    assert len(meta) == 4
    for i, m in enumerate(meta, start=1):
        assert m.anchor_idx == i and m.image_filename == f"anchor_{i:02d}.jpg"
        assert (out / m.image_filename).exists()
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(man) == 4 and all("color_bgr" in t for e in man for t in e["tracks"])

    pytest.importorskip("cv2")
    cam = make_camera_dir(
        tmp_path,
        "camera_a",
        n_frames=30,
        fps=5.0,
        image_size=(420, 120),
        with_jpegs=True,
    )
    ct = cam / "tracks_2d.csv"
    _pair_df(30, 5.0).assign(bbox_y1=4.0).to_csv(ct, index=False)
    with patch(
        f"{mod}._extract_frame_at_time", side_effect=AssertionError("no ffmpeg")
    ):
        meta2 = af.extract_anchor_frames(ct, tmp_path / "u.mp4", cam / "anchors", 3)
    assert len(meta2) == 3
    assert all((cam / "anchors" / m.image_filename).stat().st_size > 0 for m in meta2)


@pytest.mark.smoke
@pytest.mark.skipif(
    os.environ.get("RUN_SMOKE_TESTS") != "1",
    reason="Smoke tests need real deps. Set RUN_SMOKE_TESTS=1.",
)
def test_smoke_extract_anchor_frames_from_real_video(tmp_path: Path) -> None:
    env = os.environ.get("SMOKE_VIDEO_PATH")
    sample = (
        Path(env) if env else ROOT_DIR / "data/compressed/P001c_Short_Full_rapid.mp4"
    )
    if not sample.exists() or shutil.which("ffmpeg") is None:
        pytest.skip("Sample video or ffmpeg unavailable")
    tcsv = tmp_path / "tracks_2d.csv"
    tr = [
        {"track_id": 1, "track_label": "p1", "bbox": (50.0, 50.0, 150.0, 200.0)},
        {"track_id": 2, "track_label": "p2", "bbox": (300.0, 80.0, 400.0, 230.0)},
    ]
    _tracks(n_frames=16, fps=8.0, tracks=tr).to_csv(tcsv, index=False)
    meta = af.extract_anchor_frames(
        tcsv, sample, tmp_path / "anchors", 3, edge_margin_s=0.1
    )
    assert len(meta) >= 1
    assert all(
        (tmp_path / "anchors" / m.image_filename).stat().st_size > 0 for m in meta
    )

"""Tests for video_inference output schema validation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from video_inference.schema import (
    validate_manifest,
    validate_pose_3d,
    validate_session_output,
    validate_tracks_2d,
)

MOCK_DIR = (
    Path(__file__).resolve().parent / "fixtures" / "video_inference" / "mock_session"
)


def test_mock_session_and_four_person_table_valid() -> None:
    res = validate_session_output(MOCK_DIR)
    assert res.is_valid, res.errors

    df = pd.DataFrame(
        [
            {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "track_id": i,
                "track_label": f"person_{i:02d}",
                "bbox_x1": 10.0 + i,
                "bbox_y1": 20.0 + i,
                "bbox_x2": 40.0 + i,
                "bbox_y2": 80.0 + i,
                "track_confidence": 0.9,
            }
            for i in range(4)
        ]
    )
    assert validate_tracks_2d(df, max_persons=4, enforce_exact_person_count=True) == []


@pytest.mark.parametrize("bad_max", [0, True])
def test_manifest_rejects_invalid_max_persons(bad_max: object) -> None:
    m = json.loads((MOCK_DIR / "manifest.json").read_text("utf-8"))
    m["assumptions"]["max_persons"] = bad_max
    assert any("max_persons must be an integer >= 1" in e for e in validate_manifest(m))


@pytest.mark.parametrize(
    ("kind", "kw", "msg"),
    [
        ("drop", {"max_persons": 2, "enforce_exact_person_count": True}, "exactly 2"),
        ("label", {}, "inconsistent label mapping"),
        ("inf", {}, "finite"),
    ],
)
def test_tracks_2d_rejects_invalid_tables(
    kind: str, kw: dict[str, object], msg: str
) -> None:
    df = pd.read_csv(MOCK_DIR / "tracks_2d.csv")
    if kind == "drop":
        df = df[~((df["frame_idx"] == 1) & (df["track_id"] == 1))]
    elif kind == "label":
        df.loc[(df["frame_idx"] == 2) & (df["track_id"] == 0), "track_label"] = "child"
    else:
        df["bbox_x1"] = df["bbox_x1"].astype(float)
        df.loc[0, "bbox_x1"] = float("inf")
    assert any(msg in e for e in validate_tracks_2d(df, **kw))


def test_pose_duplicates_empty_csv_and_empty_output_path(tmp_path: Path) -> None:
    pose = pd.read_csv(MOCK_DIR / "pose_3d.csv")
    dup = pd.concat([pose, pose.iloc[[0]]], ignore_index=True)
    assert any("duplicate rows" in e for e in validate_pose_3d(dup))

    m = json.loads((MOCK_DIR / "manifest.json").read_text("utf-8"))
    m["assumptions"]["max_persons"] = 2
    for name in ("tracks_2d.csv", "pose_3d.csv"):
        (tmp_path / name).write_text("", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    res = validate_session_output(tmp_path)
    assert not res.is_valid and any("empty" in e for e in res.errors)

    m["outputs"]["tracks_2d"] = ""
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    assert not validate_session_output(tmp_path).is_valid

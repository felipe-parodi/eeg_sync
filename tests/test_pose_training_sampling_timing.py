"""Tests for COCO-17 constants, frame sampling/dedup, and session timing."""

from __future__ import annotations

import csv
import datetime
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from pose_training import coco, sampling, timing


def _black_extract(_v: Any, _t: Any, out: Path, *_a: Any, **_k: Any) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.zeros((32, 32, 3), dtype=np.uint8))
    return True


def _trow(
    pid: str,
    cam: str,
    g: tuple[Any, Any] = ("13:42", "23:40"),
    s: tuple[Any, Any] = ("29:22", "37:06"),
    notes: str = "",
) -> dict[str, Any]:
    return dict(
        participant_id=pid,
        camera=cam,
        grocery_start=g[0],
        grocery_end=g[1],
        storybook_start=s[0],
        storybook_end=s[1],
        notes=notes,
    )


def test_coco_constants_and_flip_symmetry() -> None:
    assert coco.NUM_KEYPOINTS == 17
    assert {len(coco.KEYPOINT_NAMES), len(coco.FLIP_IDX), len(coco.OKS_SIGMAS)} == {17}
    assert sorted(coco.FLIP_IDX) == list(range(17))
    assert all(s > 0 for s in coco.OKS_SIGMAS)
    assert (
        coco.KEYPOINT_NAMES[:5] == "nose left_eye right_eye left_ear right_ear".split()
    )
    for i, m in enumerate(coco.FLIP_IDX):
        assert coco.FLIP_IDX[m] == i
        n, mn = coco.KEYPOINT_NAMES[i], coco.KEYPOINT_NAMES[m]
        if n.startswith("left_"):
            assert mn == "right_" + n[5:]
        elif n.startswith("right_"):
            assert mn == "left_" + n[6:]
        else:
            assert m == i


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("1010_FULL_SHORT_compressed.mp4", ("1010", "SHORT")),
        ("P001_FULL_TALL_compressed.mp4", ("P001", "TALL")),
    ],
)
def test_parse_video_name(name: str, expected: tuple[str, str]) -> None:
    m = sampling.parse_video_name(name)
    assert (m.participant, m.angle) == expected


def test_parse_video_name_rejects_unexpected() -> None:
    with pytest.raises(ValueError):
        sampling.parse_video_name("random_clip.mp4")


def test_evenly_spaced_timestamps_and_dhash_dedup() -> None:
    st = sampling.evenly_spaced_timestamps(100.0, count=5, margin_frac=0.05)
    assert len(st) == 5 and st[0] >= 5.0 and st[-1] <= 95.0
    assert all(b > a for a, b in zip(st, st[1:]))
    short = sampling.evenly_spaced_timestamps(3.0, count=10, margin_frac=0.05)
    assert len(short) <= 10 and all(0.0 <= t <= 3.0 for t in short)

    img = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
    assert sampling.dhash(img) == sampling.dhash(img.copy())
    black, half = np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64, 3), np.uint8)
    half[:, 32:] = 255
    assert sampling.hamming(sampling.dhash(black), sampling.dhash(half)) > 5
    assert sampling.dedup_indices([0b0000, 0b0000, 0b1111], threshold=1) == [0, 2]


def test_assign_splits_disjoint_and_deterministic() -> None:
    pids = [f"P{i:03d}" for i in range(10)]
    sp = sampling.assign_splits(pids, n_test=3, n_val=2, seed=42)
    by = {k: {p for p, v in sp.items() if v == k} for k in ("train", "val", "test")}
    assert (len(by["test"]), len(by["val"]), len(by["train"])) == (3, 2, 5)
    assert by["test"].isdisjoint(by["val"]) and by["test"].isdisjoint(by["train"])
    assert by["val"].isdisjoint(by["train"])
    assert sampling.assign_splits(pids, 3, 2, 7) == sampling.assign_splits(
        pids, 3, 2, 7
    )


def test_timestamps_in_spans_inside_cap_and_empty() -> None:
    spans = [(100.0, 160.0), (300.0, 360.0)]
    st = sampling.timestamps_in_spans(spans, sample_fps=0.5, max_frames=100)
    assert st == sorted(st) and all(any(a <= t <= b for a, b in spans) for t in st)
    cap = sampling.timestamps_in_spans([(0.0, 60.0), (100.0, 130.0)], 1.0, 9, 0.0)
    assert len(cap) == 9 and sum(t <= 60.0 for t in cap) == 6
    assert sampling.timestamps_in_spans([], sample_fps=1.0, max_frames=10) == []


@pytest.mark.parametrize(
    ("mode", "thr", "expected"),
    [
        ("none", 6, [0, 1, 2, 3]),
        ("consecutive", 2, [0, 3]),
        ("global", 2, sampling.dedup_indices([0, 0, 0, 15], 2)),
    ],
)
def test_select_indices_modes(mode: str, thr: int, expected: list[int]) -> None:
    assert sampling.select_indices([0, 0, 0, 15], mode, threshold=thr) == expected


def test_select_indices_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        sampling.select_indices([1, 2], "bogus", threshold=1)


def test_sample_sessions_splits_and_all_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @dataclass
    class _Sess:
        participant_id: str
        camera: str
        video_path: Path
        is_sampleable: bool = True

        @property
        def session_id(self) -> str:
            return f"{self.participant_id}_{self.camera}"

        def sampling_spans(self) -> list[tuple[float, float]]:
            return [(0.0, 20.0)]

    monkeypatch.setattr(sampling, "extract_frame", _black_extract)
    sess = [_Sess(f"P{i:03d}", "SHORT", tmp_path / f"P{i}.mp4") for i in range(6)]
    kw: dict[str, Any] = dict(
        video_dir=tmp_path,
        sample_fps=0.1,
        max_frames_per_video=2,
        dedup_mode="none",
        workers=1,
    )
    c1 = sampling.SamplingConfig(
        output_dir=tmp_path / "o1", n_test_participants=1, n_val_participants=1, **kw
    )
    m1 = sampling.sample_sessions(sess, c1)
    assert {r["split"] for r in csv.DictReader(m1.open())} == {"train", "val", "test"}

    c2 = sampling.SamplingConfig(output_dir=tmp_path / "o2", all_train=True, **kw)
    m2 = sampling.sample_sessions(sess, c2)
    assert {r["split"] for r in csv.DictReader(m2.open())} == {"train"}


@pytest.mark.parametrize(("mode", "n_rows"), [("none", 3), ("global", 1)])
def test_sample_one_video_honors_dedup_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, n_rows: int
) -> None:
    monkeypatch.setattr(sampling, "ffprobe_duration", lambda *a, **k: 10.0)
    monkeypatch.setattr(sampling, "extract_frame", _black_extract)
    cfg = sampling.SamplingConfig(
        video_dir=tmp_path,
        output_dir=tmp_path / mode,
        sample_fps=0.3,
        max_frames_per_video=3,
        dedup_mode=mode,
    )
    meta = sampling.VideoMeta("P001", "SHORT")
    rows = sampling._sample_one_video(tmp_path / "v.mp4", meta, "train", cfg)
    assert len(rows) == n_rows


def test_extract_frame_rejects_stale_file_on_ffmpeg_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = tmp_path / "frame.jpg"
    stale.write_bytes(b"old")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "err"),
    )
    assert sampling.extract_frame(tmp_path / "v.mp4", 1.0, stale) is False
    assert not stale.exists()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("13:42", 822),
        ("22:52 video ends", 1372),
        ("video ends", None),
        (None, None),
        ("", None),
        ("1:05:30", 3930),
        ("102:15", 6135),
        (datetime.time(1, 5, 30), 3930.0),
        (datetime.timedelta(minutes=25, seconds=10), 1510.0),
    ],
)
def test_parse_mmss_formats(raw: Any, expected: float | int | None) -> None:
    assert timing.parse_mmss(raw) == expected


def test_subtract_exclusions_and_extra_person() -> None:
    out_split = timing.subtract_exclusions([(0.0, 100.0)], [(40.0, 60.0)])
    assert out_split == [(0.0, 40.0), (60.0, 100.0)]
    assert timing.subtract_exclusions([(0.0, 100.0)], [(0.5, 100.0)], 1.0) == []
    assert timing.extra_person_exclusions("nothing here") == []
    ex = timing.extra_person_exclusions("Extra Person 18:33-19:07 21:50-22:35")
    assert [(e.start_s, e.end_s) for e in ex] == [(1113, 1147), (1310, 1355)]


def test_build_sessions_windows_notes_and_exclusions() -> None:
    s = timing.build_sessions([_trow("P001", "Short")], timing.DEFAULT_VIDEO_DIR)[0]
    assert s.camera_id == "camera_a" and s.windows[0].start_s == 822
    assert [w.name for w in s.windows] == ["grocery", "storybook"]

    r1 = _trow("1011", "short", ("17:26", "27:44"), ("32:03", None), "35:30 video cuts")
    rec = timing.build_sessions([r1])[0]
    assert [w for w in rec.windows if w.name == "storybook"][0].end_s == 35 * 60 + 30

    r_cut = _trow("P007", "tall", ("10:22", "21:33"), ("26:35", None), "cut at 26:35")
    r_ep = _trow(
        "P009", "SHORT", ("10:00", "20:00"), ("15:00", None), "Extra Person 18:33-19:07"
    )
    for row in (r_cut, r_ep):
        assert [w.name for w in timing.build_sessions([row])[0].windows] == ["grocery"]

    no_vid = _trow("P004", "Short", (None, None), (None, None), "No camera footage")
    assert timing.build_sessions([no_vid]) == []

    r18 = _trow(
        "1018", "short", ("19:55", "37:17"), ("44:54", "52:56"), "bathroom break"
    )
    s18 = timing.build_sessions([r18])[0]
    assert "EEG headband re-fit gap" in [e.reason for e in s18.exclusions]
    assert len([sp for sp in s18.sampling_spans() if sp[0] < 44 * 60]) == 2

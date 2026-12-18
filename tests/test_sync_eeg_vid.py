"""Tests for sync_eeg_vid (EEG I/O, viewer, multi-clap, plotting, red-light)."""

from __future__ import annotations

import warnings
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use("Agg")
tomllib = pytest.importorskip("tomllib", reason="requires Python 3.11+")

import sync_eeg_vid
from sync_eeg_vid import (
    VideoFrameViewer,
    eeg_io,
    extract_eeg_segment,
    find_sync_from_csv,
    find_sync_from_raw_eeg,
    find_sync_pulse,
    plot_eeg_data,
    plot_sync_timeline,
    red_light,
    sync_videos,
    validate_file_paths,
)
from sync_eeg_vid.red_light import (
    RedLightEvent,
    camera_offset_from_events,
    detect_red_light_events,
    find_presentation_windows,
)
from sync_eeg_vid.util import _strip_quotes, format_time, parse_timestamp

FPS, W, H = 30.0, 160, 120
LED_DIM, LED_LIT, HAND = (40, 40, 150), (170, 170, 255), (110, 140, 210)


def _write_raw_eeg_txt(path: Path) -> None:
    path.write_text(
        "%OpenBCI Raw EEG Data\n%Sample Rate = 250 Hz\n"
        "Sample Index,Analog Channel 0\n0,257\n1,\n2,257\n3,1\n4,1\n",
        encoding="utf-8",
    )


def _make_mock_cap(
    total: int = 300,
    fps: float = 30.0,
    w: int = 640,
    h: int = 360,
    fail: set[int] | None = None,
) -> MagicMock:
    fail, state, cap = fail or set(), {"pos": 0}, MagicMock()
    cap.isOpened.return_value = True
    props = {
        cv2.CAP_PROP_FPS: fps,
        cv2.CAP_PROP_FRAME_COUNT: float(total),
        cv2.CAP_PROP_FRAME_WIDTH: float(w),
        cv2.CAP_PROP_FRAME_HEIGHT: float(h),
    }
    cap.get.side_effect = lambda p: (
        float(state["pos"]) if p == cv2.CAP_PROP_POS_FRAMES else props.get(p, 0.0)
    )
    cap.set.side_effect = (
        lambda p, v: (
            state.__setitem__("pos", int(v)) if p == cv2.CAP_PROP_POS_FRAMES else None
        )
        or True
    )

    def _read():
        idx = state["pos"]
        state["pos"] += 1
        if idx in fail or not (0 <= idx < total):
            return False, None
        return True, np.full((h, w, 3), idx % 255, dtype=np.uint8)

    cap.read.side_effect = _read
    return cap


def _patch_cv2_viewer(
    stack: ExitStack, cap: MagicMock, *, wait_kw: dict | None = None, prop: float = 1.0
) -> tuple[MagicMock, MagicMock]:
    stack.enter_context(patch("sync_eeg_vid.viewer.cv2.VideoCapture", return_value=cap))
    for fn in ("namedWindow", "imshow", "setWindowProperty", "waitKey"):
        stack.enter_context(patch(f"sync_eeg_vid.viewer.cv2.{fn}"))
    stack.enter_context(
        patch("sync_eeg_vid.viewer.cv2.getWindowProperty", return_value=prop)
    )
    if wait_kw is not None:
        stack.enter_context(patch("sync_eeg_vid.viewer.cv2.waitKeyEx", **wait_kw))
    m_d = stack.enter_context(patch("sync_eeg_vid.viewer.cv2.destroyWindow"))
    m_all = stack.enter_context(patch("sync_eeg_vid.viewer.cv2.destroyAllWindows"))
    return m_d, m_all


def _write_rl_video(
    path: Path,
    n_frames: int,
    led_on: set[int],
    hold: set[int],
    *,
    red_shirt: set[int] | None = None,
    white_core: bool = False,
) -> Path:
    rng = np.random.default_rng(1 if white_core else 0)
    noise = 4 if white_core else 6
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(n_frames):
        frame = np.full((H, W, 3), (170, 180, 185), np.uint8)
        if not white_core:
            cv2.rectangle(frame, (0, 80), (W, H), (90, 110, 120), -1)
        frame = np.clip(
            frame + rng.integers(-noise, noise, frame.shape), 0, 255
        ).astype(np.uint8)
        if red_shirt and i in red_shirt:
            cv2.rectangle(frame, (5, 60), (65, 117), (50, 40, 160), -1)
        if i in hold:
            cv2.rectangle(frame, (30, 5), (135, 117), HAND, -1)
            if white_core:
                cv2.rectangle(frame, (40, 35), (53, 65), LED_DIM, -1)
                c = (220, 220, 255) if i in led_on else LED_DIM
                cv2.rectangle(frame, (90, 45), (96, 57), c, -1)
            else:
                cv2.rectangle(frame, (55, 58), (95, 62), (40, 160, 40), -1)
                c = LED_LIT if i in led_on else LED_DIM
                cv2.rectangle(frame, (72, 44), (78, 58), c, -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture(scope="module")
def rl_videos(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("red_light")
    h150, h360 = set(range(150, 300)), set(range(150, 360))
    return {
        "hold_dim": _write_rl_video(d / "hd.avi", 450, set(), h150),
        "red_shirt": _write_rl_video(
            d / "rs.avi", 300, set(), set(), red_shirt=set(range(300))
        ),
        "single": _write_rl_video(d / "s.avi", 450, set(range(210, 220)), h150),
        "double": _write_rl_video(
            d / "d.avi", 540, set(range(180, 186)) | set(range(300, 306)), h360
        ),
        "short": _write_rl_video(d / "sh.avi", 90, set(), set()),
        "white": _write_rl_video(
            d / "w.avi", 240, set(range(120, 128)), set(range(60, 180)), white_core=True
        ),
    }


# --- Core EEG sync, util, viewer, plotting ---------------------------------


def test_pyproject_entrypoint_and_public_exports() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["eeg-sync"] == "sync_eeg_vid.cli:main"
    expected = set(
        "VideoFrameViewer extract_eeg_segment find_sync_from_csv "
        "find_sync_from_raw_eeg find_sync_pulse main plot_eeg_data "
        "plot_sync_timeline sync_eeg_to_video sync_two_eeg_files "
        "sync_videos validate_file_paths".split()
    )
    assert set(sync_eeg_vid.__all__) == expected
    assert all(hasattr(sync_eeg_vid, name) for name in expected)
    assert not hasattr(eeg_io, "_read_eeg_sample_rate")


def test_validate_file_paths_valid_and_duplicates(tmp_path: Path) -> None:
    base = {"eeg_file_a": str(tmp_path / "a.txt"), "eeg_file_b": None}
    ok, errs = validate_file_paths(
        {**base, "video_a": str(tmp_path / "a.mov"), "video_b": str(tmp_path / "b.mkv")}
    )
    assert ok and errs == []
    ok, errs = validate_file_paths(
        {
            **base,
            "video_a": str(tmp_path / "a.mp4"),
            "video_b": str(tmp_path / "." / "a.mp4"),
        }
    )
    assert not ok and any("Duplicate" in e for e in errs)


def test_find_sync_from_csv_nan_and_cross_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "ir_cleaned.csv"
    p.write_text(
        "Time (sec),Value\n0.000,257\n0.004,\n0.008,257\n0.012,1\n", encoding="utf-8"
    )
    assert find_sync_from_csv(p) == pytest.approx(0.012)

    bad = tmp_path / "nan_time.csv"
    bad.write_text("Time (sec),Value\n0.0,257\n,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not finite"):
        find_sync_from_csv(bad)

    monkeypatch.setattr(eeg_io, "CHUNK_SIZE", 3)
    cross = tmp_path / "cross.csv"
    cross.write_text(
        "Time (sec),Value\n0.000,257\n0.004,256\n0.008,1\n0.012,1\n0.016,257\n",
        encoding="utf-8",
    )
    assert find_sync_from_csv(cross, min_consecutive=2) == pytest.approx(0.008)


def test_find_sync_raw_eeg_debounce_hardening_and_dropped_packets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(eeg_io, "CHUNK_SIZE", 4)
    raw = tmp_path / "raw_hardened.txt"
    raw.write_text(
        "%OpenBCI Raw EEG Data\n%Sample Rate = 250.0 Hz\n\n"
        "Sample Index,Analog Channel 0\n"
        "0,0,extra_trailing\n1,256,\n2,258,\n5,1,\n%mid-file comment\n6,1,\n7,257,\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ts = find_sync_from_raw_eeg(raw)
    assert ts == pytest.approx(3 / 250)
    assert any("dropped OpenBCI packet" in str(w.message) for w in caught)


@pytest.mark.parametrize(
    ("csv_name", "body", "pass_csv", "prefer", "src", "expected_t"),
    [
        (
            "session[1]fixed_irBlaster.csv",
            "a,b\n1,2\n",
            False,
            True,
            "TXT: session[1].txt",
            3 / 250,
        ),
        (
            "session[1]_fixed_irBlaster.csv",
            "Time,W\n0,0\n",
            True,
            True,
            "TXT: session[1].txt",
            3 / 250,
        ),
        (
            "only_cleaned.csv",
            "Time (sec),Value\n0.0,257\n0.04,1\n",
            True,
            False,
            "CSV: only_cleaned.csv",
            0.04,
        ),
    ],
)
def test_find_sync_pulse_fallbacks(
    tmp_path: Path,
    csv_name: str,
    body: str,
    pass_csv: bool,
    prefer: bool,
    src: str,
    expected_t: float,
) -> None:
    txt, csv_p = tmp_path / "session[1].txt", tmp_path / csv_name
    _write_raw_eeg_txt(txt)
    csv_p.write_text(body, encoding="utf-8")
    t, got_src = find_sync_pulse(csv_p if pass_csv else txt, prefer_csv=prefer)
    assert got_src == src and t == pytest.approx(expected_t)


def test_extract_eeg_segment_subsample_precision_and_eof_warning(
    tmp_path: Path,
) -> None:
    txt = tmp_path / "session.txt"
    _write_raw_eeg_txt(txt)
    with pytest.raises(ValueError, match="video_end must be greater than video_start"):
        extract_eeg_segment(txt, video_start=10.0, video_end=5.0, eeg_video_offset=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        seg = extract_eeg_segment(
            txt, video_start=1.005, video_end=2.0, eeg_video_offset=1.0
        )
    assert seg["Time_EEG"].iloc[0] == pytest.approx(1 / 250)
    assert seg["Time_Video"].iloc[0] == pytest.approx(1 + 1 / 250)
    assert any("EOF" in str(w.message) for w in caught)


def test_util_timestamp_format_and_strip_quotes() -> None:
    assert parse_timestamp("1:15:30.5") == pytest.approx(4530.5)
    assert parse_timestamp("1:23.5") == pytest.approx(83.5)
    assert parse_timestamp(42) == pytest.approx(42.0)
    for bad in ("-1:30", "1:-5", "1:60", "nan", "inf", -1.0, float("nan")):
        with pytest.raises(ValueError):
            parse_timestamp(bad)
    assert (format_time(59.9999), format_time(-5.0), format_time(-0.0001)) == (
        "1:00.000",
        "-0:05.000",
        "0:00.000",
    )
    for raw in (
        '"/tmp/my folder/a.mp4"',
        "/tmp/my folder/a.mp4",
        r"/tmp/my\ folder/a.mp4",
    ):
        assert _strip_quotes(raw) == "/tmp/my folder/a.mp4"


def test_viewer_keys_cache_close_failure_and_multiclap(tmp_path: Path) -> None:
    vid = tmp_path / "dummy.mp4"
    vid.write_bytes(b"fake")
    cap = _make_mock_cap(300, 30.0)
    with ExitStack() as stack:
        m_d, m_all = _patch_cv2_viewer(
            stack, cap, wait_kw={"return_value": -1}, prop=0.0
        )
        viewer = VideoFrameViewer(vid)
        moves = [
            (2555904, 10, 11),
            (2424832, 10, 9),
            (2490368, 10, 40),
            (2621440, 40, 10),
            (63235, 10, 11),
            (65361, 10, 9),
            (ord("D"), 10, 11),
            (ord("A"), 10, 9),
            (0, 10, 10),
            (1, 10, 10),
            (2, 10, 10),
            (3, 10, 10),
        ]
        for key, start, exp in moves:
            assert viewer._calculate_new_frame(key, start) == exp
        assert viewer._handle_key(ord("Q"), 10, 0.3) == {}

        cap.set.reset_mock()
        assert all(viewer._read_frame(i) is not None for i in range(65))
        assert cap.set.call_count == 1 and len(viewer.frame_cache) == 60
        assert 0 not in viewer.frame_cache and 64 in viewer.frame_cache
        assert viewer.find_frame() == {}
        m_d.assert_called_once()
        m_all.assert_not_called()
        assert cap.release.called

    with ExitStack() as stack:
        _patch_cv2_viewer(stack, _make_mock_cap(10, fail={0}))
        with pytest.raises(RuntimeError, match="Could not decode frame 0"):
            VideoFrameViewer(vid).find_frame()

    keys = iter([ord("C"), ord("c"), 2555904, ord("c"), 13])
    with ExitStack() as stack:
        _patch_cv2_viewer(
            stack, _make_mock_cap(100), wait_kw={"side_effect": lambda _: next(keys)}
        )
        claps = VideoFrameViewer(vid).find_multiple_frames()
    assert claps is not None and [c["frame_number"] for c in claps] == [0, 1]


def test_sync_videos_sorts_claps_and_reports_drift_and_ddof1(tmp_path: Path) -> None:
    va, vb = tmp_path / "a.mp4", tmp_path / "b.mp4"
    va.write_bytes(b"a")
    vb.write_bytes(b"b")
    claps_a = [
        {"frame_number": 300, "timestamp": 10.0, "time_formatted": "0:10.000"},
        {"frame_number": 3000, "timestamp": 110.005, "time_formatted": "1:50.005"},
    ]
    claps_b = [
        {"frame_number": 0, "timestamp": 0.0, "time_formatted": "0:00.000"},
        {"frame_number": 3000, "timestamp": 100.0, "time_formatted": "1:40.000"},
    ]
    with patch(
        "sync_eeg_vid.sync_pipeline._mark_video_claps", side_effect=[claps_a, claps_b]
    ):
        res = sync_videos(va, vb)
    assert res is not None
    assert res["offset"] == pytest.approx(10.0025)
    assert res["offset_std"] == pytest.approx(np.std([10.0, 10.005], ddof=1))
    assert res["drift_ppm"] == pytest.approx(50.0, abs=1e-3)
    assert len(res["residuals"]) == 2 and max(
        abs(r) for r in res["residuals"]
    ) == pytest.approx(0.0, abs=1e-9)


def test_plotting_edge_cases(tmp_path: Path) -> None:
    plt.close(
        plot_sync_timeline(
            {"eeg_sync_time": 10.0, "video_sync_time": 15.0, "offset": 5.0},
            {"claps_a": [], "claps_b": [], "offset": 2.0, "offset_std": 0.0},
        )
    )
    txt = tmp_path / "eeg.txt"
    txt.write_text(
        "%OpenBCI\n%Sample Rate = 250 Hz\nSample Index,EXG Channel 0,Analog Channel 0\n"
        "0,10.5,257\n1,11.0,257\n2,10.0,1\n3,9.5,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        plot_eeg_data(txt, start_time=-1.0)
    with pytest.raises(ValueError):
        plot_eeg_data(txt, channels=[], show_ir=False)
    plt.close(
        plot_eeg_data(txt, start_time=0.0, duration=0.02, channels=[0], show_ir=True)
    )


# --- Red-light detection ---------------------------------------------------


def test_red_light_holds_and_flashes(rl_videos: dict[str, Path]) -> None:
    windows = find_presentation_windows(rl_videos["hold_dim"], min_hold_s=2.0)
    assert len(windows) == 1
    assert windows[0][0] == pytest.approx(150 / FPS, abs=0.25)
    assert windows[0][1] == pytest.approx(299 / FPS, abs=0.25)
    assert detect_red_light_events(rl_videos["hold_dim"]) == []
    assert find_presentation_windows(rl_videos["red_shirt"]) == []

    events = detect_red_light_events(rl_videos["single"])
    assert len(events) == 1 and isinstance(events[0], RedLightEvent)
    ev = events[0]
    assert ev.frame == 210 and ev.onset_s == pytest.approx(210 / FPS, abs=1e-6)
    assert ev.duration_s == pytest.approx(10 / FPS, abs=1.5 / FPS)
    x1, y1, x2, y2 = ev.box
    assert x1 <= 75 <= x2 and y1 <= 50 <= y2

    dedup = detect_red_light_events(
        rl_videos["single"], holds=[(5.0, 6.2), (7.8, 10.0)], margin_s=1.0
    )
    assert [e.frame for e in dedup] == [210]
    assert [
        e.frame for e in detect_red_light_events(rl_videos["white"], holds=[(2.0, 6.0)])
    ] == [120]


@pytest.mark.parametrize(
    ("kwargs", "expected"), [({}, [180, 300]), ({"start_s": 8.0, "end_s": 15.0}, [300])]
)
def test_multiple_flashes_and_search_window(
    rl_videos: dict[str, Path], kwargs: dict[str, float], expected: list[int]
) -> None:
    assert [
        e.frame for e in detect_red_light_events(rl_videos["double"], **kwargs)
    ] == expected


def test_red_light_bounds_and_unknown_frame_count(
    rl_videos: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    video = rl_videos["short"]
    assert find_presentation_windows(video, start_s=999.0) == []
    assert find_presentation_windows(video, start_s=-5.0, end_s=2.0) == []
    real_open, released = red_light._open, []

    class _Wrap:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def release(self) -> None:
            released.append(True)
            self._inner.release()

    monkeypatch.setattr(
        red_light, "_open", lambda p: (_Wrap(real_open(p)[0]), real_open(p)[1], 0)
    )
    assert find_presentation_windows(video) == [] and released == [True]


def _ev(t: float) -> RedLightEvent:
    return RedLightEvent(onset_s=t, frame=0, duration_s=0.2, box=(0, 0, 1, 1), score=1)


def test_camera_offset_valid_and_errors() -> None:
    assert camera_offset_from_events(
        [_ev(100.0), _ev(160.0)], [_ev(62.5), _ev(122.5)]
    ) == pytest.approx(37.5)
    for a, b, match in [
        ([100.0, 160.0], [62.5, 140.0], None),
        ([100.0, 160.0], [62.5], "Mismatched"),
    ]:
        with pytest.raises(ValueError, match=match):
            camera_offset_from_events([_ev(t) for t in a], [_ev(t) for t in b])

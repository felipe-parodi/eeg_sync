"""Regression tests for PR-A EEG-sync bugfixes (viewer, eeg_io, red_light, util, docs)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from sync_eeg_vid import eeg_io, red_light, viewer
from sync_eeg_vid.eeg_io import (
    _find_non_baseline_mask,
    find_sync_from_csv,
    find_sync_from_raw_eeg,
    find_sync_pulse,
)
from sync_eeg_vid.red_light import (
    _background,
    _merge_frame_ranges,
    detect_red_light_events,
    find_presentation_windows,
)
from sync_eeg_vid.util import _strip_quotes, format_time, parse_timestamp
from sync_eeg_vid.viewer import (
    ARROW_KEY_DOWN,
    ARROW_KEY_DOWN_MAC,
    ARROW_KEY_DOWN_WIN,
    ARROW_KEY_LEFT,
    ARROW_KEY_LEFT_MAC,
    ARROW_KEY_LEFT_WIN,
    ARROW_KEY_RIGHT,
    ARROW_KEY_RIGHT_MAC,
    ARROW_KEY_RIGHT_WIN,
    ARROW_KEY_UP,
    ARROW_KEY_UP_MAC,
    ARROW_KEY_UP_WIN,
    KEYBOARD_POLL_MS,
    VideoFrameViewer,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_viewer(total_frames: int = 300, fps: float = 30.0) -> VideoFrameViewer:
    """Create a VideoFrameViewer without touching disk or real OpenCV GUI."""
    v = object.__new__(VideoFrameViewer)
    v.video_path = Path("fake_video.mp4")
    v.max_display_width = 1920
    v.fps = fps
    v.total_frames = total_frames
    v.width = 320
    v.height = 240
    v.duration = total_frames / fps
    v.scale = 1.0
    v.frame_cache = {}
    v.window_name = None

    cap = MagicMock()
    cap.get.return_value = 0.0
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cap.read.return_value = (True, frame)
    v.cap = cap
    return v


def _write_red_light_video(
    path: Path,
    n_frames: int,
    led_on: set[int],
    hold: set[int],
    fps: float = 30.0,
) -> Path:
    w, h = 320, 240
    led_dim = (40, 40, 150)
    led_lit = (170, 170, 255)
    hand = (110, 140, 210)
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), (170, 180, 185), np.uint8)
        cv2.rectangle(frame, (0, 160), (w, h), (90, 110, 120), -1)
        frame = np.clip(frame + rng.integers(-6, 6, frame.shape), 0, 255).astype(
            np.uint8
        )
        if i in hold:
            cv2.rectangle(frame, (60, 10), (270, 235), hand, -1)
            x, y = 150, 100
            cv2.rectangle(frame, (x - 40, y + 16), (x + 40, y + 24), (40, 160, 40), -1)
            color = led_lit if i in led_on else led_dim
            cv2.rectangle(frame, (x - 6, y - 12), (x + 6, y + 15), color, -1)
        writer.write(frame)
    writer.release()
    return path


# ---------------------------------------------------------------------------
# 1. viewer.py tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "right_key,left_key,up_key,down_key",
    [
        (ARROW_KEY_RIGHT_WIN, ARROW_KEY_LEFT_WIN, ARROW_KEY_UP_WIN, ARROW_KEY_DOWN_WIN),
        (ARROW_KEY_RIGHT_MAC, ARROW_KEY_LEFT_MAC, ARROW_KEY_UP_MAC, ARROW_KEY_DOWN_MAC),
        (ARROW_KEY_RIGHT, ARROW_KEY_LEFT, ARROW_KEY_UP, ARROW_KEY_DOWN),
    ],
)
def test_viewer_arrow_keycodes_all_platforms(
    right_key: int, left_key: int, up_key: int, down_key: int
) -> None:
    v = _make_mock_viewer(total_frames=300, fps=30.0)
    assert v._calculate_new_frame(right_key, 100, allow_wasd=False) == 101
    assert v._calculate_new_frame(left_key, 100, allow_wasd=False) == 99
    assert v._calculate_new_frame(up_key, 100, allow_wasd=False) == 130
    assert v._calculate_new_frame(down_key, 100, allow_wasd=False) == 70


def test_viewer_low_bytes_0_to_3_do_not_trigger_navigation() -> None:
    """Truncated keycodes 0-3 must not masquerade as arrow keys."""
    v = _make_mock_viewer(total_frames=300, fps=30.0)
    for bogus_code in (0, 1, 2, 3, -1):
        assert v._calculate_new_frame(bogus_code, 100, allow_wasd=True) == 100


def test_viewer_wasd_navigation_respects_flag_and_caps_lock() -> None:
    v = _make_mock_viewer(total_frames=300, fps=30.0)
    assert v._calculate_new_frame(ord("d"), 100, allow_wasd=True) == 101
    assert v._calculate_new_frame(ord("D"), 100, allow_wasd=True) == 101
    assert v._calculate_new_frame(ord("a"), 100, allow_wasd=True) == 99
    assert v._calculate_new_frame(ord("A"), 100, allow_wasd=True) == 99
    assert v._calculate_new_frame(ord("w"), 100, allow_wasd=True) == 130
    assert v._calculate_new_frame(ord("W"), 100, allow_wasd=True) == 130
    assert v._calculate_new_frame(ord("s"), 100, allow_wasd=True) == 70
    assert v._calculate_new_frame(ord("S"), 100, allow_wasd=True) == 70
    # Disabled when allow_wasd=False
    assert v._calculate_new_frame(ord("d"), 100, allow_wasd=False) == 100
    assert v._calculate_new_frame(ord("w"), 100, allow_wasd=False) == 100


def test_viewer_find_frame_uses_waitkeyex_and_windows_arrows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v = _make_mock_viewer(total_frames=300, fps=30.0)
    wait_calls: list[int] = []
    keys = iter([-1, ARROW_KEY_RIGHT_WIN, ARROW_KEY_UP_WIN, ord(" ")])

    monkeypatch.setattr(viewer.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "setWindowProperty", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "destroyWindow", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "waitKey", lambda *a, **k: -1)
    monkeypatch.setattr(viewer.cv2, "getWindowProperty", lambda *a, **k: 1.0)

    def fake_wait_key_ex(delay: int) -> int:
        wait_calls.append(delay)
        return next(keys)

    monkeypatch.setattr(viewer.cv2, "waitKeyEx", fake_wait_key_ex)

    result = v.find_frame(window_name="TestWin")
    assert wait_calls == [KEYBOARD_POLL_MS] * 4
    assert KEYBOARD_POLL_MS == 50
    assert result is not None
    assert result["marked"] is True
    assert result["frame_number"] == 31  # +1 frame, +30 frames (+1s)


def test_viewer_find_frame_exits_cleanly_when_window_closed_via_x(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v = _make_mock_viewer(total_frames=300, fps=30.0)
    visibilities = iter([1.0, 0.0])  # open on poll 1, closed via X on poll 2

    monkeypatch.setattr(viewer.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "setWindowProperty", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "waitKey", lambda *a, **k: -1)
    monkeypatch.setattr(viewer.cv2, "waitKeyEx", lambda delay: -1)
    monkeypatch.setattr(
        viewer.cv2,
        "getWindowProperty",
        lambda name, prop: next(visibilities),
    )

    # Simulate cv2.error when destroying an already-closed window
    def raise_destroy(*a, **k):
        raise cv2.error("NULL window")

    monkeypatch.setattr(viewer.cv2, "destroyWindow", raise_destroy)

    result = v.find_frame(window_name="CloseMe")
    assert result is None
    assert v.window_name is None


def test_viewer_find_multiple_frames_supports_wasd_and_window_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v = _make_mock_viewer(total_frames=300, fps=30.0)
    keys = iter([ord("d"), ARROW_KEY_RIGHT_WIN, ord("C"), ord(" ")])

    monkeypatch.setattr(viewer.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "setWindowProperty", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "destroyWindow", lambda *a, **k: None)
    monkeypatch.setattr(viewer.cv2, "waitKey", lambda *a, **k: -1)
    monkeypatch.setattr(viewer.cv2, "getWindowProperty", lambda *a, **k: 1.0)
    monkeypatch.setattr(viewer.cv2, "waitKeyEx", lambda delay: next(keys))

    claps = v.find_multiple_frames(window_name="MultiClap")
    assert claps is not None
    assert len(claps) == 1
    assert claps[0]["frame_number"] == 2  # +1 via 'd', +1 via Windows RIGHT arrow

    # Closing via X returns None cleanly
    monkeypatch.setattr(viewer.cv2, "waitKeyEx", lambda delay: -1)
    monkeypatch.setattr(viewer.cv2, "getWindowProperty", lambda *a, **k: 0.0)
    assert v.find_multiple_frames(window_name="MultiClapClose") is None


# ---------------------------------------------------------------------------
# 2. eeg_io.py tests
# ---------------------------------------------------------------------------


def test_find_sync_from_raw_eeg_debounces_startup_glitch_and_1lsb_noise(
    tmp_path: Path,
) -> None:
    txt = tmp_path / "noisy.txt"
    lines = [
        "%OpenBCI Raw EEG Data",
        "%Sample Rate = 250.0 Hz",
        "",
        "Sample Index, EXG Channel 0, Analog Channel 0",
        "0, 0.1, 0,",  # single-sample startup glitch at sample 0
        "1, 0.2, 257,",
        "2, 0.3, 256,",  # 1-LSB ADC fluctuation
        "3, 0.4, 258,",  # 1-LSB ADC fluctuation
        "4, 0.5, nan,",
        "5, 0.6, inf,",
        "6, 0.7, -inf,",
        "7, 0.8, 1,",  # single isolated spike
        "8, 0.9, 257,",
        "9, 1.0, 1,",  # real sustained IR pulse starts at row 9
        "10, 1.1, 1,",
        "11, 1.2, 257,",
    ]
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sync_t = find_sync_from_raw_eeg(txt)
    assert sync_t == pytest.approx(9 / 250.0)


def test_find_sync_from_raw_eeg_streams_across_chunk_boundary(
    tmp_path: Path,
) -> None:
    txt = tmp_path / "chunked.txt"
    rows = [
        "%OpenBCI Raw EEG Data",
        "%Sample Rate = 250 Hz",
        "Sample Index,EXG Channel 0,Analog Channel 0",
    ]
    for i in range(12):
        # Pulse starts at row 7 (last row of chunk 0 when chunksize=8) and continues at row 8
        val = 1 if i in (7, 8) else 257
        rows.append(f"{i},0.0,{val}")
    txt.write_text("\n".join(rows) + "\n", encoding="utf-8")

    sync_t = find_sync_from_raw_eeg(txt, chunksize=8)
    assert sync_t == pytest.approx(7 / 250.0)


def test_find_sync_from_raw_eeg_uses_usecols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    txt = tmp_path / "wide.txt"
    txt.write_text(
        "%Sample Rate = 250 Hz\n"
        "Sample Index,EXG Channel 0,EXG Channel 1,Analog Channel 0\n"
        "0,10,20,257\n"
        "1,11,21,1\n"
        "2,12,22,1\n",
        encoding="utf-8",
    )
    seen_usecols: list[object] = []
    real_read_csv = eeg_io.pd.read_csv

    def spy_read_csv(*args, **kwargs):
        seen_usecols.append(kwargs.get("usecols"))
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(eeg_io.pd, "read_csv", spy_read_csv)
    sync_t = find_sync_from_raw_eeg(txt, chunksize=2)
    assert sync_t == pytest.approx(1 / 250.0)
    assert ["Analog Channel 0"] in seen_usecols


def test_find_sync_from_csv_guards_non_finite_values_and_timestamps(
    tmp_path: Path,
) -> None:
    # inf / -inf / NaN / 1-LSB noise in Value are ignored; real pulse detected
    csv_ok = tmp_path / "ok.csv"
    csv_ok.write_text(
        "Time (sec),Value,Extra\n"
        "0.000,257,a\n"
        "0.004,256,b\n"
        "0.008,258,c\n"
        "0.012,inf,d\n"
        "0.016,-inf,e\n"
        "0.020,nan,f\n"
        "0.024,1,g\n"
        "0.028,1,h\n",
        encoding="utf-8",
    )
    assert find_sync_from_csv(csv_ok, chunksize=3) == pytest.approx(0.024)
    assert find_sync_from_csv(
        csv_ok, min_consecutive_samples=2, chunksize=3
    ) == pytest.approx(0.024)

    # NaN / inf timestamp on pulse row raises ValueError instead of returning nan
    csv_bad_ts = tmp_path / "bad_ts.csv"
    csv_bad_ts.write_text(
        "Time (sec),Value\n0.000,257\n,1\n0.008,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not finite"):
        find_sync_from_csv(csv_bad_ts)


def test_non_baseline_mask_rejects_inf_and_nan() -> None:
    import pandas as pd

    s = pd.Series([257.0, 256.0, 258.0, np.nan, np.inf, -np.inf, 1.0, 0.0])
    mask = _find_non_baseline_mask(s, 257.0)
    assert mask.tolist() == [False, False, False, False, False, False, True, True]


def test_find_sync_pulse_handles_brackets_and_explicit_csv_prefer_false(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "session[1]_irBlaster.csv"
    csv_path.write_text(
        "Time (sec),Value\n0.0,257\n0.5,1\n0.504,1\n",
        encoding="utf-8",
    )
    t, src = find_sync_pulse(csv_path, prefer_csv=False)
    assert t == pytest.approx(0.5)
    assert src == f"CSV: {csv_path.name}"


# ---------------------------------------------------------------------------
# 3. red_light.py tests
# ---------------------------------------------------------------------------


def test_merge_frame_ranges_merges_overlapping_and_adjacent() -> None:
    assert _merge_frame_ranges([(10, 50), (40, 80), (80, 100), (120, 150)]) == [
        (10, 100),
        (120, 150),
    ]


def test_detect_red_light_events_no_duplicates_for_overlapping_hold_margins(
    tmp_path: Path,
) -> None:
    # Flash at frame 210 (7.0s) inside two close holds whose +-1.0s margins overlap
    video = _write_red_light_video(
        tmp_path / "overlap.avi",
        n_frames=360,
        led_on=set(range(210, 218)),
        hold=set(range(120, 300)),
    )
    holds = [
        (4.0, 6.8),
        (7.2, 9.5),
    ]  # margins (3.0..7.8) and (6.2..10.5) overlap at 7.0s!

    events = detect_red_light_events(video, holds=holds, margin_s=1.0)
    assert [e.frame for e in events] == [210]


def test_background_guards_zero_negative_and_empty_captures() -> None:
    empty_cap = MagicMock()
    empty_cap.read.return_value = (False, None)

    assert _background(empty_cap, 30.0, 0, 0.0, 10.0) is None
    assert _background(empty_cap, 30.0, -1, 0.0, 10.0) is None
    assert _background(empty_cap, 30.0, 100, 1000.0, 1010.0) is None


def test_find_presentation_windows_and_detect_always_release_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Zero frame count returns [] cleanly and releases cap
    cap_zero = MagicMock()
    cap_zero.isOpened.return_value = True
    cap_zero.get.side_effect = lambda prop: (30.0 if prop == cv2.CAP_PROP_FPS else 0.0)
    cap_zero.read.return_value = (False, None)
    monkeypatch.setattr(red_light.cv2, "VideoCapture", lambda *a: cap_zero)

    assert find_presentation_windows("dummy.mp4") == []
    assert cap_zero.release.call_count == 1

    # 2. Exception during scanning still releases cap in find_presentation_windows
    cap_err = MagicMock()
    cap_err.isOpened.return_value = True
    cap_err.get.side_effect = lambda prop: (30.0 if prop == cv2.CAP_PROP_FPS else 300.0)
    cap_err.read.side_effect = RuntimeError("decode boom")
    monkeypatch.setattr(red_light.cv2, "VideoCapture", lambda *a: cap_err)

    with pytest.raises(RuntimeError, match="decode boom"):
        find_presentation_windows("dummy.mp4")
    assert cap_err.release.call_count == 1

    # 3. Exception during detect_red_light_events still releases cap
    cap_err2 = MagicMock()
    cap_err2.isOpened.return_value = True
    cap_err2.get.side_effect = lambda prop: (
        30.0 if prop == cv2.CAP_PROP_FPS else 300.0
    )
    cap_err2.read.side_effect = RuntimeError("onset boom")
    monkeypatch.setattr(red_light.cv2, "VideoCapture", lambda *a: cap_err2)

    with pytest.raises(RuntimeError, match="onset boom"):
        detect_red_light_events("dummy.mp4", holds=[(1.0, 2.0)])
    assert cap_err2.release.call_count == 1


# ---------------------------------------------------------------------------
# 4. util.py tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1:23", 83.0),
        ("1:23.5", 83.5),
        ("1:15:30", 4530.0),
        ("1:02:03.25", 3723.25),
        ("0:00:05", 5.0),
        ("83", 83.0),
        (83.5, 83.5),
    ],
)
def test_parse_timestamp_supports_hms_and_ms(raw, expected: float) -> None:
    assert parse_timestamp(raw) == pytest.approx(expected)


@pytest.mark.parametrize(
    "bad",
    [
        "-1:30",
        "1:-30",
        "-5",
        "nan",
        "inf",
        "-inf",
        "1:60:00",
        "1:2:3:4",
        "",
        float("nan"),
        float("inf"),
    ],
)
def test_parse_timestamp_rejects_invalid_and_non_finite(bad) -> None:
    with pytest.raises(ValueError):
        parse_timestamp(bad)


def test_format_time_handles_negative_and_carry() -> None:
    assert format_time(83.456) == "1:23.456"
    assert format_time(59.9999) == "1:00.000"
    assert format_time(-5.0) == "-0:05.000"
    assert format_time(-0.0001) == "0:00.000"
    with pytest.raises(ValueError):
        format_time(float("nan"))


def test_strip_quotes_allows_unquoted_paths_with_spaces() -> None:
    assert (
        _strip_quotes(r"C:\Users\Felipe Parodi\My Videos\session 1.mp4")
        == r"C:\Users\Felipe Parodi\My Videos\session 1.mp4"
    )
    assert (
        _strip_quotes(r'"C:\Users\Felipe Parodi\My Videos\session 1.mp4"')
        == r"C:\Users\Felipe Parodi\My Videos\session 1.mp4"
    )
    assert (
        _strip_quotes("/Users/alice/My Folder/video 1.mp4")
        == "/Users/alice/My Folder/video 1.mp4"
    )
    assert (
        _strip_quotes(r"/Users/alice/My\ Folder/video\ 1.mp4")
        == "/Users/alice/My Folder/video 1.mp4"
    )


# ---------------------------------------------------------------------------
# 5. docs/eeg_sync/ math/sign checks
# ---------------------------------------------------------------------------


def test_docs_eeg_sync_sign_and_math_fixes() -> None:
    docs_dir = Path(__file__).resolve().parents[1] / "docs" / "eeg_sync"

    tutorial = (docs_dir / "TUTORIAL_POSE_EEG.md").read_text(encoding="utf-8")
    assert "eeg_b_data['time'] + eeg_b_to_a_offset" in tutorial
    assert "eeg_b_data['time'] - eeg_b_to_a_offset" not in tutorial
    assert "eeg_b['time_aligned']" in tutorial

    drift = (docs_dir / "CLOCK_DRIFT.md").read_text(encoding="utf-8")
    assert "0.72 seconds" in drift
    assert "1-2 seconds drift" not in drift
    assert "duration_a = eeg_a['Time (sec)'].max()" not in drift

    how_to = (docs_dir / "HOW_TO_USE_SYNC.md").read_text(encoding="utf-8")
    assert "eeg_segment.iloc[:, :8]" not in how_to
    assert "EXG Channel" in how_to

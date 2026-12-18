"""Interactive video frame viewer for precise synchronization."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .util import _require_cv2, _validate_file_exists, format_time, parse_timestamp

try:
    import cv2
except ImportError:
    cv2 = None

ARROW_KEY_LEFT, ARROW_KEY_RIGHT, ARROW_KEY_UP, ARROW_KEY_DOWN = 81, 83, 82, 84
ARROW_KEYS_LEFT = frozenset({81, 65361, 63234, 2424832})
ARROW_KEYS_RIGHT = frozenset({83, 65363, 63235, 2555904})
ARROW_KEYS_UP = frozenset({82, 65362, 63232, 2490368})
ARROW_KEYS_DOWN = frozenset({84, 65364, 63233, 2621440})
KEY_ESC, KEY_ENTER, KEY_ENTER_LF = 27, 13, 10
MAX_DISPLAY_WIDTH, KEYBOARD_POLL_MS = 1920, 50
MAX_CACHE_FRAMES, MAX_DECODE_FAILURES = 60, 5

_NAV_SPEC: List[Tuple[Any, Optional[float], int]] = [
    (ARROW_KEYS_LEFT, None, -1),
    (ARROW_KEYS_RIGHT, None, 1),
    (ARROW_KEYS_UP, 1.0, 1),
    (ARROW_KEYS_DOWN, 1.0, -1),
    ((ord(","), ord("<")), 10.0, -1),
    ((ord("."), ord(">")), 10.0, 1),
    ((ord("["), ord("{")), 60.0, -1),
    ((ord("]"), ord("}")), 60.0, 1),
]
_NAV_KEYS = {k: (sec, sgn) for ks, sec, sgn in _NAV_SPEC for k in ks}
_WASD_KEYS: Dict[int, Tuple[Optional[float], int]] = {
    ord("a"): (None, -1),
    ord("d"): (None, 1),
    ord("w"): (1.0, 1),
    ord("s"): (1.0, -1),
}


def _norm_key(key: int) -> int:
    """Lowercase ASCII letters while keeping extended keycodes intact."""
    return key + 32 if 65 <= key <= 90 else key


class VideoFrameViewer:
    """Fast interactive video frame viewer with LRU caching and cross-platform keys."""

    def __init__(
        self, video_path: Union[str, Path], max_display_width: int = MAX_DISPLAY_WIDTH
    ) -> None:
        _require_cv2()
        self.video_path = _validate_file_exists(video_path)
        self.max_display_width = max_display_width
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.fps <= 0 or self.total_frames <= 0:
            self.close()
            raise ValueError(
                f"Invalid metadata: fps={self.fps}, frames={self.total_frames}"
            )

        self.duration = self.total_frames / self.fps
        self.scale = min(1.0, max_display_width / self.width) if self.width else 1.0
        self.frame_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._last_read_frame: Optional[int] = None

    def close(self) -> None:
        """Release OpenCV capture handle without affecting other windows."""
        cap = getattr(self, "cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def __enter__(self) -> VideoFrameViewer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def jump_to_timestamp(self, timestamp: Union[str, float]) -> None:
        """Seek video capture to ``timestamp`` (seconds or ``M:SS``/``H:MM:SS``)."""
        idx = max(
            0, min(int(parse_timestamp(timestamp) * self.fps), self.total_frames - 1)
        )
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        self._last_read_frame = None

    def _read_frame(self, frame_num: int) -> Optional[np.ndarray]:
        """Read ``frame_num`` using a 60-frame LRU cache and sequential-read shortcut."""
        if frame_num in self.frame_cache:
            self.frame_cache.move_to_end(frame_num)
            return self.frame_cache[frame_num].copy()
        if self._last_read_frame is None or frame_num != self._last_read_frame + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self._last_read_frame = None
            return None
        self._last_read_frame = frame_num
        self.frame_cache[frame_num] = frame.copy()
        if len(self.frame_cache) > MAX_CACHE_FRAMES:
            self.frame_cache.popitem(last=False)
        return frame

    def _render_hud(
        self,
        frame: np.ndarray,
        current_frame: int,
        current_time: float,
        extra_lines: List[Tuple[str, Tuple[int, int, int], float]],
    ) -> np.ndarray:
        """Resize frame if needed and draw non-overlapping status HUD."""
        if self.scale < 1.0:
            sz = (int(self.width * self.scale), int(self.height * self.scale))
            disp = cv2.resize(frame, sz, interpolation=cv2.INTER_LINEAR)
        else:
            disp = frame.copy()

        dh, dw = disp.shape[:2]
        s = min(1.0, max(0.45, dw / 1280.0))
        fs, th, lh = 1.4 * s, max(1, int(round(2 * s))), int(28 * s)
        th2 = max(1, th - 1)
        bw = min(dw - 20, int(580 * s))
        bh = min(dh - 20, int(100 * s) + len(extra_lines) * lh)
        cv2.rectangle(disp, (10, 10), (10 + bw, 10 + bh), (0, 0, 0), -1)

        t_str = format_time(current_time)
        f_str = f"Frame {current_frame}/{self.total_frames}"
        rows = [
            (int(48 * s), t_str, (0, 255, 0), fs, cv2.FONT_HERSHEY_DUPLEX, th),
            (
                int(80 * s),
                f_str,
                (255, 255, 255),
                fs * 0.52,
                cv2.FONT_HERSHEY_SIMPLEX,
                th2,
            ),
        ]
        for i, (txt, col, rel) in enumerate(extra_lines, 1):
            rows.append(
                (
                    int(80 * s) + i * lh,
                    txt,
                    col,
                    fs * rel,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    th2,
                )
            )
        for ry, txt, col, sc, font, thick in rows:
            cv2.putText(disp, txt, (20, ry), font, sc, col, thick)
        return disp

    def _create_display_frame(
        self,
        frame: np.ndarray,
        current_frame: int,
        current_time: float,
        paused: bool = True,
    ) -> np.ndarray:
        """Create display frame with single-mark timestamp overlay."""
        extra = (
            [("[PAUSED - Arrows/WASD to navigate]", (0, 255, 255), 0.48)]
            if paused
            else []
        )
        return self._render_hud(frame, current_frame, current_time, extra)

    def _handle_key(
        self, key: int, current_frame: int, current_time: float
    ) -> Optional[Dict[str, Any]]:
        """Handle mark/quit keys for single-frame mode."""
        k = _norm_key(key)
        if k in (ord("q"), KEY_ESC):
            return {}
        if k == ord(" "):
            tf = format_time(current_time)
            print(f"\nMarked: Frame {current_frame} at {tf} ({current_time:.4f}s)")
            return {
                "frame_number": current_frame,
                "timestamp": current_time,
                "time_formatted": tf,
                "marked": True,
            }
        return None

    def _calculate_new_frame(
        self, key: int, current_frame: int, allow_wasd: bool = True
    ) -> int:
        """Compute new clamped frame index for navigation keycodes."""
        k = _norm_key(key)
        spec = _NAV_KEYS.get(k) or (_WASD_KEYS.get(k) if allow_wasd else None)
        if spec is None:
            return current_frame
        secs, sign = spec
        step = 1 if secs is None else max(1, int(self.fps * secs))
        return max(0, min(current_frame + sign * step, self.total_frames - 1))

    def _run_viewer_loop(
        self,
        window_name: str,
        start_timestamp: Optional[Union[str, float]],
        render_fn: Callable[[np.ndarray, int, float], np.ndarray],
        on_key: Callable[[int, int, float], Tuple[bool, Any, bool]],
        cancel_value: Any,
    ) -> Any:
        """Unified OpenCV event loop with window-close detection and safe teardown."""
        if start_timestamp is not None:
            self.jump_to_timestamp(start_timestamp)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cur = max(
            0, min(int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)), self.total_frames - 1)
        )
        cur_t, redraw, first, fails = cur / self.fps, True, True, 0
        try:
            while True:
                if redraw:
                    frame = self._read_frame(cur)
                    if frame is None:
                        fails += 1
                        if cur > 0 and fails < MAX_DECODE_FAILURES:
                            cur -= 1
                            continue
                        raise RuntimeError(
                            f"Could not decode frame {cur} ({self.video_path.name})"
                        )
                    fails, cur_t = 0, cur / self.fps
                    cv2.imshow(window_name, render_fn(frame, cur, cur_t))
                    if first:
                        for v in (1, 0):
                            try:
                                cv2.setWindowProperty(
                                    window_name, cv2.WND_PROP_TOPMOST, v
                                )
                            except Exception:
                                pass
                        first = False
                    redraw = False

                key = cv2.waitKeyEx(KEYBOARD_POLL_MS)
                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        return cancel_value
                except cv2.error:
                    return cancel_value
                if key == -1:
                    continue

                done, val, want_redraw = on_key(key, cur, cur_t)
                if done:
                    return val
                if want_redraw:
                    redraw = True
                    continue
                nxt = self._calculate_new_frame(key, cur, allow_wasd=True)
                if nxt != cur:
                    cur, redraw = nxt, True
        finally:
            try:
                cv2.destroyWindow(window_name)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self.close()

    def find_frame(
        self,
        window_name: str = "Frame Finder",
        start_timestamp: Optional[Union[str, float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Interactive single-frame finder; returns frame dict or ``{}`` if cancelled."""
        print(
            f"\nVideo: {self.video_path.name} ({format_time(self.duration)}, {self.fps:.1f} fps)"
        )
        print("Arrows/WASD +-1f/+-1s | ,/. +-10s | [/] +-1m | SPACE mark | Q/ESC quit")

        def _on_key(key: int, idx: int, t: float) -> Tuple[bool, Any, bool]:
            res = self._handle_key(key, idx, t)
            return (True, res, False) if res is not None else (False, None, False)

        return self._run_viewer_loop(
            window_name,
            start_timestamp,
            lambda f, idx, t: self._create_display_frame(f, idx, t, paused=True),
            _on_key,
            {},
        )

    def find_multiple_frames(
        self,
        window_name: str = "Mark Multiple Claps",
        start_timestamp: Optional[Union[str, float]] = None,
        expected_count: Optional[int] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Interactive multi-clap frame marker; returns list of clap dicts or ``None``."""
        print(
            f"\nMulti-clap: {self.video_path.name} | C mark | U undo | ENTER save | Q quit"
        )
        marked: List[Dict[str, Any]] = []

        def _render(frame: np.ndarray, idx: int, t: float) -> np.ndarray:
            cnt = (
                f"Marked: {len(marked)}/{expected_count}"
                if expected_count
                else f"Marked: {len(marked)}"
            )
            ok = not expected_count or len(marked) == expected_count
            lines: List[Tuple[str, Tuple[int, int, int], float]] = [
                (f"{cnt} claps", (0, 255, 0) if ok else (0, 165, 255), 0.48)
            ]
            if marked:
                s = ", ".join(c["time_formatted"] for c in marked[-5:])
                lines.append((f"Claps: {s}", (100, 200, 255), 0.43))
            lines.append(("[C: mark | U: undo | ENTER: save]", (200, 200, 200), 0.43))
            return self._render_hud(frame, idx, t, lines)

        def _on_key(key: int, idx: int, t: float) -> Tuple[bool, Any, bool]:
            k = _norm_key(key)
            if k == ord("c"):
                if any(c["frame_number"] == idx for c in marked):
                    return False, None, False
                tf = format_time(t)
                marked.append(
                    {"frame_number": idx, "timestamp": t, "time_formatted": tf}
                )
                print(f"\nMarked clap #{len(marked)} at {tf} (frame {idx})")
                return False, None, True
            if k == ord("u") and marked:
                marked.pop()
                return False, None, True
            if k in (ord(" "), KEY_ENTER, KEY_ENTER_LF) and marked:
                return True, marked, False
            if k in (ord("q"), KEY_ESC):
                return True, None, False
            return False, None, False

        return self._run_viewer_loop(
            window_name, start_timestamp, _render, _on_key, None
        )

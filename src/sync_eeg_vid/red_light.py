"""Automatic detection of the red sync light (IR-blaster LED) in video."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .util import _require_cv2, format_time, parse_timestamp

try:
    import cv2
except ImportError:  # pragma: no cover - checked by _require_cv2
    cv2 = None

RED_MIN, RED_RATIO_MIN = 110, 0.58
LIT_PIXEL_RED_MIN, LIT_PIXEL_MARGIN_MIN = 230, 50
MIN_AREA_FRAC, MAX_AREA_FRAC = 2e-4, 3e-2
HOLD_LED_MIN_AREA_FRAC, HOLD_LED_MIN_SAMPLES = 3e-4, 2
HOLD_COVERED_MIN, COVER_DIFF_MIN = 0.35, 90
LIT_ABS_MIN, LIT_RED_MIN, CARRY_BOX_S = 150.0, 200, 0.15
LIT_RISE_MIN, BASELINE_S, WORK_WIDTH = 40.0, 1.0, 320
Box = tuple[int, int, int, int]


@dataclass
class RedLightEvent:
    """One LED onset in video time and source pixel coordinates."""

    onset_s: float
    frame: int
    duration_s: float
    box: Box
    score: float


@dataclass
class _Candidate:
    lit: float
    area_frac: float
    box: Box


def _lit_score(frame: np.ndarray, box: Box, allow_white_core: bool = False) -> float:
    """Median ``(R + min(G, B)) / 2`` in ``box``; 0 unless red is near saturation."""
    x1, y1, x2, y2 = box
    patch = frame[y1:y2, x1:x2].astype(np.int16)
    if patch.size == 0:
        return 0.0
    r, lo = patch[..., 2], np.minimum(patch[..., 0], patch[..., 1])
    mr, mm = float(np.median(r)), float(np.median(r - lo))
    white = allow_white_core and mr >= 240 and mm >= 15
    if not white and (mr < LIT_RED_MIN or mm < LIT_PIXEL_MARGIN_MIN):
        return 0.0
    return float(np.median((r + lo) / 2.0))


def _frame_candidates(frame: np.ndarray, scale: float = 1.0) -> list[_Candidate]:
    """Compact, LED-shaped red blobs in one BGR frame."""
    x = frame.astype(np.int16)
    r, margin = x[..., 2], x[..., 2] - np.maximum(x[..., 1], x[..., 0])
    red = ((margin > RED_RATIO_MIN * r) & (r > RED_MIN)) | (
        (r >= LIT_PIXEL_RED_MIN) & (margin >= LIT_PIXEL_MARGIN_MIN)
    )
    n, _, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    area_tot = frame.shape[0] * frame.shape[1]
    out: list[_Candidate] = []
    for j in range(1, n):
        bx, by, w, h, area = (int(v) for v in stats[j])
        frac = area / area_tot
        if not (MIN_AREA_FRAC <= frac <= MAX_AREA_FRAC):
            continue
        if not (0.6 <= h / w <= 5.0) or area / (w * h) < 0.4:
            continue
        lit = _lit_score(frame, (bx, by, bx + w, by + h))
        box = tuple(int(round(v / scale)) for v in (bx, by, bx + w, by + h))
        out.append(_Candidate(lit, frac, box))
    return out


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _open(video_path: str | Path) -> tuple[object, float, int]:
    """Open video -> ``(cap, fps, total_frames)`` (``total=0`` if unknown)."""
    _require_cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    rfps = cap.get(cv2.CAP_PROP_FPS)
    rtot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, (float(rfps) if rfps and rfps > 0 else 30.0), max(0, rtot)


def _resize(frame: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    sc = min(1.0, width / frame.shape[1])
    if sc < 1.0:
        frame = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    return frame, sc


def _clamp_bounds(
    fps: float, total: int, start_s: float | None, end_s: float | None
) -> tuple[float, float | None]:
    lo = max(0.0, start_s or 0.0)
    if total > 0:
        dur = total / fps
        return lo, min(end_s, dur) if end_s is not None else dur
    return lo, end_s


def _background(
    cap: object, fps: float, total: int, start_s: float, end_s: float | None
) -> np.ndarray | None:
    """Median frame of the camera's usual view, or ``None`` if no frames decode."""
    frames: list[np.ndarray] = []
    if total > 0:
        lo = max(0, int((start_s - 600) * fps))
        hi = min(
            total, int(((end_s if end_s is not None else total / fps) + 600) * fps)
        )
        if hi <= lo:
            return None
        num = min(150, max(1, (hi - lo) // max(1, int(fps))))
        for idx in np.linspace(lo, max(lo, hi - 1), num=num).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(_resize(fr, WORK_WIDTH)[0])
    else:
        stride, idx = max(1, int(round(fps))), 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while len(frames) < 150 and cap.grab():
            if idx % stride == 0:
                ok, fr = cap.retrieve()
                if ok and fr is not None:
                    frames.append(_resize(fr, WORK_WIDTH)[0])
            idx += 1
    return np.median(np.stack(frames), axis=0).astype(np.int16) if frames else None


def find_presentation_windows(
    video_path: str | Path,
    start_s: float | None = None,
    end_s: float | None = None,
    min_hold_s: float = 3.0,
    max_gap_s: float = 1.0,
    step_s: float = 0.2,
) -> list[tuple[float, float]]:
    """Find ``(start_s, end_s)`` holds where the LED board is held close to the lens."""
    cap, fps, total = _open(video_path)
    try:
        lo_s, hi_s = _clamp_bounds(fps, total, start_s, end_s)
        if hi_s is not None and lo_s >= hi_s:
            return []
        bg = _background(cap, fps, total, lo_s, hi_s)
        if bg is None:
            return []
        s_idx, stride = int(round(lo_s * fps)), max(1, int(round(step_s * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s_idx)
        samples: list[tuple[float, bool]] = []
        idx = s_idx
        while (hi_s is None or idx / fps <= hi_s) and cap.grab():
            if (idx - s_idx) % stride == 0:
                ok, fr = cap.retrieve()
                if not ok or fr is None:
                    break
                sm, _ = _resize(fr, WORK_WIDTH)
                cov = (np.abs(sm.astype(np.int16) - bg).sum(-1) > COVER_DIFF_MIN).mean()
                if float(cov) >= HOLD_COVERED_MIN:
                    led = max((c.area_frac for c in _frame_candidates(sm)), default=0.0)
                    samples.append((idx / fps, led >= HOLD_LED_MIN_AREA_FRAC))
            idx += 1
    finally:
        cap.release()

    runs: list[tuple[float, float, int]] = []
    for t, seen in samples:
        if runs and t - runs[-1][1] <= max_gap_s:
            runs[-1] = (runs[-1][0], t, runs[-1][2] + int(seen))
        else:
            runs.append((t, t, int(seen)))
    holds = [
        r for r in runs if r[1] - r[0] >= min_hold_s and r[2] >= HOLD_LED_MIN_SAMPLES
    ]
    holds.sort(key=lambda r: r[2], reverse=True)
    return [
        (max(lo_s, r[0]), min(hi_s, r[1]) if hi_s is not None else r[1]) for r in holds
    ]


def _onsets_in_range(
    cap: object, fps: float, first: int, last: int, min_gap_s: float
) -> list[RedLightEvent]:
    """Scan frames ``[first, last)`` for LED brightening onsets."""
    if last <= first:
        return []
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    lit: list[float] = []
    boxes: list[Box] = []
    indices: list[int] = []
    dim_boxes: list[list[Box]] = []
    carry_n = max(1, int(round(CARRY_BOX_S * fps)))

    for idx in range(first, last):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        sm, sc = _resize(fr, 2 * WORK_WIDTH)
        cands = _frame_candidates(sm, sc)
        cur_dims = [c.box for c in cands if c.lit == 0.0]
        dim_boxes.append(cur_dims)
        lit_cands = [c for c in cands if c.lit > 0.0]
        if lit_cands:
            best = max(lit_cands, key=lambda c: c.area_frac)
            lit.append(best.lit)
            boxes.append(best.box)
        else:
            best_score, best_box = 0.0, (0, 0, 0, 0)
            recent = {b for f_dims in dim_boxes[-carry_n - 1 : -1] for b in f_dims}
            for b in recent:
                if any(_overlap(b, cd) for cd in cur_dims):
                    continue
                sbox = tuple(int(round(v * sc)) for v in b)
                score = _lit_score(sm, sbox, allow_white_core=True)
                if score > best_score:
                    best_score, best_box = score, b
            lit.append(best_score)
            boxes.append(best_box)
        indices.append(idx)

    arr = np.asarray(lit, dtype=float)
    base_n = max(1, int(round(BASELINE_S * fps)))
    lb = max(1, base_n // 2)
    events: list[RedLightEvent] = []
    i = 0
    while i < len(arr):
        base = float(np.median(arr[max(0, i - base_n) : i])) if i else 0.0
        rise = arr[i] - base
        before = dim_boxes[max(0, i - lb) : i]
        was_dim = any(_overlap(b, boxes[i]) for fd in before for b in fd)
        if arr[i] >= LIT_ABS_MIN and rise >= LIT_RISE_MIN and was_dim:
            keep = max(LIT_ABS_MIN, base + LIT_RISE_MIN / 2)
            j = i
            while j + 1 < len(arr) and arr[j + 1] >= keep:
                j += 1
            onset = indices[i] / fps
            if (
                events
                and onset - (events[-1].onset_s + events[-1].duration_s) < min_gap_s
            ):
                events[-1].duration_s = (indices[j] + 1) / fps - events[-1].onset_s
            else:
                ev = RedLightEvent(
                    onset, indices[i], (j - i + 1) / fps, boxes[i], float(rise)
                )
                events.append(ev)
            i = j + 1
            continue
        i += 1
    return events


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching ``(lo, hi)`` intervals."""
    merged: list[tuple[float, float]] = []
    for lo, hi in sorted(intervals):
        if hi <= lo:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def detect_red_light_events(
    video_path: str | Path,
    start_s: float | None = None,
    end_s: float | None = None,
    min_gap_s: float = 0.5,
    holds: Sequence[tuple[float, float]] | None = None,
    margin_s: float = 1.0,
) -> list[RedLightEvent]:
    """Find frames where the red sync LED switches on inside board holds."""
    if holds is None:
        holds = find_presentation_windows(video_path, start_s, end_s)
    cap, fps, total = _open(video_path)
    try:
        lo_b, hi_b = _clamp_bounds(fps, total, start_s, end_s)
        exp = [
            (
                max(hs - margin_s, lo_b),
                min(he + margin_s, hi_b) if hi_b is not None else he + margin_s,
            )
            for hs, he in holds
        ]
        events: list[RedLightEvent] = []
        for lo, hi in _merge_intervals(exp):
            f0, f1 = max(0, int(round(lo * fps))), int(round(hi * fps)) + 1
            events.extend(
                _onsets_in_range(
                    cap, fps, f0, min(total, f1) if total > 0 else f1, min_gap_s
                )
            )
    finally:
        cap.release()
    return sorted(events, key=lambda e: e.onset_s)


def camera_offset_from_events(
    events_a: Sequence[RedLightEvent],
    events_b: Sequence[RedLightEvent],
    tolerance_s: float = 0.5,
) -> float:
    """Compute ``time_a = time_b + offset`` from matched LED onsets in both cameras."""
    if not events_a or not events_b:
        raise ValueError("Both cameras need at least one red-light event.")
    if len(events_a) != len(events_b):
        raise ValueError(
            f"Mismatched event counts: A={len(events_a)}, B={len(events_b)}."
        )
    diffs = np.array([a.onset_s - b.onset_s for a, b in zip(events_a, events_b)])
    offset = float(np.median(diffs))
    if np.any(np.abs(diffs - offset) > tolerance_s):
        raise ValueError(
            f"Red-light events disagree (offsets {diffs.round(3).tolist()})."
        )
    return offset


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: find the red sync light in one video and optionally write JSON."""
    p = argparse.ArgumentParser(description="Find the red sync light in a video.")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--hint", help="Approximate time (M:SS or seconds).")
    p.add_argument("--window", type=float, default=120.0, help="+-s around --hint.")
    p.add_argument("--start", help="Search start (M:SS or seconds).")
    p.add_argument("--end", help="Search end (M:SS or seconds).")
    p.add_argument("--out", type=Path, help="Write JSON results to this file.")
    args = p.parse_args(argv)

    s_s = parse_timestamp(args.start) if args.start else None
    e_s = parse_timestamp(args.end) if args.end else None
    if args.hint:
        h = parse_timestamp(args.hint)
        s_s = max(0.0, h - args.window) if s_s is None else s_s
        e_s = h + args.window if e_s is None else e_s

    holds = find_presentation_windows(args.video, s_s, e_s)
    events = detect_red_light_events(args.video, s_s, e_s, holds=holds)
    print(f"Light board held: {len(holds)} time(s)")
    for s, e in holds:
        print(f"  {format_time(s)} - {format_time(e)}")
    print(f"Red light onsets: {len(events)} time(s)")
    for ev in events:
        print(
            f"  {format_time(ev.onset_s)} (frame {ev.frame}, lit {ev.duration_s:.2f} s)"
        )
    if args.out:
        out = {
            "video": str(args.video),
            "presentation_windows_s": holds,
            "events": [asdict(e) for e in events],
        }
        args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Interactive OpenCV track ID annotator."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from video_analysis._common import (
    bbox_iou,
    build_cli_parser,
    color_for_track,
    format_time_ms,
    parse_time,
    read_frame_index,
)
from video_analysis.track_correction import load_corrections

_KEY_ESC, _KEY_CTRL_S, MAX_DISPLAY_WIDTH = 27, 19, 1920
_ARROW_LEFT = {81, 2, 2424832, 65361}
_ARROW_RIGHT = {83, 3, 2555904, 65363}
_ARROW_UP = {82, 0, 2490368, 65362}
_ARROW_DOWN = {84, 1, 2621440, 65364}
_parse_time, _format_time = parse_time, format_time_ms


@dataclass
class TrackAnnotatorConfig:
    """Configuration for the interactive track annotator."""

    session_dir: str
    camera: str = "camera_a"
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    iou_threshold: float = 0.3
    keyframe_interval_s: float = 60.0
    display_fps: float = 5.0
    source_fps: Optional[float] = None


@dataclass
class _AnnotatorState:
    tracks_df: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)
    frame_indices: List[int] = field(default_factory=list)
    display_indices: List[int] = field(default_factory=list)
    cursor: int = 0
    selected_bbox_idx: int = -1
    corrections: Dict[int, Dict[int, int]] = field(default_factory=dict)
    needs_redraw: bool = True
    fps: float = 30.0
    timestamps: Dict[int, float] = field(default_factory=dict)


def _read_source_fps_from_manifest(camera_dir: Path, default: float = 30.0) -> float:
    path = camera_dir / "manifest.json"
    if not path.exists():
        return default
    try:
        sources = (
            json.loads(path.read_text(encoding="utf-8")).get("source_videos") or []
        )
    except json.JSONDecodeError:
        return default
    fps = sources[0].get("fps") if sources else None
    return float(fps) if isinstance(fps, (int, float)) and fps > 0 else default


def load_tracks(
    tracks_csv: Path,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
) -> pd.DataFrame:
    """Load and filter tracks CSV by frame or timestamp range."""
    if not tracks_csv.exists():
        raise FileNotFoundError(f"Tracks CSV not found: {tracks_csv}")
    df = pd.read_csv(tracks_csv)
    if start_s is not None and "timestamp_s" in df.columns:
        df = df[df["timestamp_s"] >= start_s]
    elif start_frame > 0:
        df = df[df["frame_idx"] >= start_frame]
    if end_s is not None and "timestamp_s" in df.columns:
        df = df[df["timestamp_s"] < end_s]
    elif end_frame is not None:
        df = df[df["frame_idx"] < end_frame]
    return df.reset_index(drop=True)


def _bboxes_for_frame(tracks_df: pd.DataFrame, frame_idx: int) -> List[Dict[str, Any]]:
    sub = tracks_df[tracks_df["frame_idx"] == frame_idx]
    if sub.empty:
        return []
    cs = (
        sub["track_confidence"].to_numpy(float)
        if "track_confidence" in sub.columns
        else np.ones(len(sub))
    )
    cols = (
        sub["track_id"],
        sub["bbox_x1"],
        sub["bbox_y1"],
        sub["bbox_x2"],
        sub["bbox_y2"],
        cs,
    )
    return [
        {
            "track_id": int(t),
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2),
            "confidence": float(c),
        }
        for t, x1, y1, x2, y2, c in zip(*cols)
    ]


def _point_in_bbox(px: int, py: int, box: Dict[str, Any], scale: float) -> bool:
    return (
        box["x1"] * scale <= px <= box["x2"] * scale
        and box["y1"] * scale <= py <= box["y2"] * scale
    )


def bbox_iou_dict(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """Compute IoU between two bbox dicts (keys x1,y1,x2,y2)."""
    return bbox_iou(
        (a["x1"], a["y1"], a["x2"], a["y2"]), (b["x1"], b["y1"], b["x2"], b["y2"])
    )


def propagate_corrections(
    tracks_df: pd.DataFrame,
    corrections: Dict[int, Dict[int, int]],
    source_frame: int,
    frame_indices: List[int],
    iou_threshold: float = 0.3,
) -> Dict[int, Dict[int, int]]:
    """Propagate corrections forward using 1-to-1 greedy IoU matching."""
    if source_frame not in corrections:
        return corrections
    sm = corrections[source_frame]
    refs = {
        sm[b["track_id"]]: b
        for b in _bboxes_for_frame(tracks_df, source_frame)
        if b["track_id"] in sm
    }
    if not refs:
        return corrections
    propagated = 0
    for idx in frame_indices[frame_indices.index(source_frame) + 1 :]:
        if idx in corrections:
            break
        cur = _bboxes_for_frame(tracks_df, idx)
        if not cur:
            break
        pairs = [
            (bbox_iou_dict(rb, cb), nid, ci)
            for nid, rb in refs.items()
            for ci, cb in enumerate(cur)
        ]
        pairs.sort(key=lambda p: p[0], reverse=True)
        used_r, used_c, remap, new_ref = set(), set(), {}, {}
        for iou, nid, ci in pairs:
            if iou < iou_threshold:
                break
            if nid in used_r or ci in used_c:
                continue
            used_r.add(nid)
            used_c.add(ci)
            if cur[ci]["track_id"] != nid:
                remap[cur[ci]["track_id"]] = nid
            new_ref[nid] = cur[ci]
        if remap:
            corrections[idx] = remap
            propagated += 1
        if not new_ref:
            break
        refs = new_ref
    print(f"[annotator] propagated corrections to {propagated} frames")
    return corrections


def _draw_overlay(
    image: np.ndarray,
    boxes: List[Dict[str, Any]],
    frame_idx: int,
    state: _AnnotatorState,
    scale: float,
    corrections: Dict[int, Dict[int, int]],
) -> np.ndarray:
    fcorr = corrections.get(frame_idx, {})
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, b in enumerate(boxes):
        orig = b["track_id"]
        disp = fcorr.get(orig, orig)
        col = color_for_track(disp)
        x1, y1, x2, y2 = (int(b[k] * scale) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(
            image, (x1, y1), (x2, y2), col, 4 if i == state.selected_bbox_idx else 2
        )
        lbl = f"id={disp}" + (f" (was {orig})" if orig != disp else "")
        cv2.putText(image, lbl, (x1, max(20, y1 - 8)), font, 0.6, col, 2, cv2.LINE_AA)

    cv2.rectangle(image, (8, 8), (470, 100), (0, 0, 0), -1)
    ts = state.timestamps.get(frame_idx, frame_idx / state.fps)
    sel = (
        f"Selected: box #{state.selected_bbox_idx}"
        if state.selected_bbox_idx >= 0
        else "No box selected"
    )
    n_c = sum(len(v) for v in corrections.values())
    hud = (
        (f"Frame {frame_idx}  |  {_format_time(ts)}", 35, 0.65, (0, 255, 0), 2),
        (f"Corrections: {n_c}  |  Click bbox, press 0-3", 60, 0.5, (200, 200, 200), 1),
        (sel, 85, 0.5, (0, 255, 255), 1),
    )
    for text, y, fs, col, th in hud:
        cv2.putText(image, text, (16, y), font, fs, col, th)
    return image


def _frame_maps(
    frames_dir: Path, tracks_df: pd.DataFrame
) -> Tuple[Dict[int, Path], Dict[int, float]]:
    paths: Dict[int, Path] = {}
    times = (
        {
            int(f): float(t)
            for f, t in tracks_df.groupby("frame_idx")["timestamp_s"].first().items()
        }
        if "timestamp_s" in tracks_df.columns
        else {}
    )
    idx = read_frame_index(frames_dir)
    if idx is not None and {"frame_idx", "image_name"} <= set(idx.columns):
        paths = {
            int(f): frames_dir / str(n)
            for f, n in zip(idx["frame_idx"], idx["image_name"])
        }
        if "timestamp_s" in idx.columns:
            times.update(
                {int(f): float(t) for f, t in zip(idx["frame_idx"], idx["timestamp_s"])}
            )
    return paths, times


def _apply_assignment(
    corrections: Dict[int, Dict[int, int]], frame_idx: int, old_id: int, new_id: int
) -> None:
    if old_id == new_id:
        remap = corrections.get(frame_idx)
        if remap and old_id in remap:
            del remap[old_id]
            if not remap:
                del corrections[frame_idx]
    else:
        corrections.setdefault(frame_idx, {})[old_id] = new_id


def run_annotator(config: TrackAnnotatorConfig) -> Optional[Path]:
    """Launch the interactive track annotator."""
    cdir = Path(config.session_dir) / config.camera
    fdir = cdir / "frames"
    if not fdir.exists():
        raise FileNotFoundError(f"Frames dir not found: {fdir}")
    fps = (
        config.source_fps
        if config.source_fps is not None
        else _read_source_fps_from_manifest(cdir)
    )
    tracks_df = load_tracks(
        cdir / "tracks_2d.csv",
        start_s=parse_time(config.start_time) if config.start_time else None,
        end_s=parse_time(config.end_time) if config.end_time else None,
    )
    if tracks_df.empty:
        return None

    fids = sorted(int(f) for f in tracks_df["frame_idx"].unique())
    fpaths, times = _frame_maps(fdir, tracks_df)
    step = max(1, int(round(fps / config.display_fps)))
    state = _AnnotatorState(tracks_df, fids, fids[::step], fps=fps, timestamps=times)
    cpath = cdir / "track_corrections.json"
    if cpath.exists():
        state.corrections = load_corrections(cpath)

    def _fpath(fi: int) -> Path:
        return fpaths.get(fi, fdir / f"frame_{fi + 1:06d}.jpg")

    sample = cv2.imread(str(_fpath(fids[0])))
    if sample is None:
        raise FileNotFoundError(f"Cannot read frame: {_fpath(fids[0])}")
    ih, iw = sample.shape[:2]
    scale = min(1.0, MAX_DISPLAY_WIDTH / iw)
    click: List[Optional[Tuple[int, int]]] = [None]
    win = "Track Annotator"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def _on_mouse(ev: int, x: int, y: int, _f: int, _p: Any) -> None:
        if ev == cv2.EVENT_LBUTTONDOWN:
            click[0] = (x, y)

    cv2.setMouseCallback(win, _on_mouse)
    try:
        while True:
            fi = state.display_indices[state.cursor]
            if state.needs_redraw:
                img = cv2.imread(str(_fpath(fi)))
                if img is None:
                    img = np.zeros((ih, iw, 3), dtype=np.uint8)
                    cv2.putText(
                        img,
                        f"Missing frame {fi}",
                        (20, max(40, ih // 2)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                if scale < 1.0:
                    img = cv2.resize(img, (int(iw * scale), int(ih * scale)))
                boxes = _bboxes_for_frame(tracks_df, fi)
                cv2.imshow(
                    win, _draw_overlay(img, boxes, fi, state, scale, state.corrections)
                )
                state.needs_redraw = False
            if click[0] is not None:
                px, py = click[0]
                click[0] = None
                boxes = _bboxes_for_frame(tracks_df, fi)
                state.selected_bbox_idx = next(
                    (
                        i
                        for i, b in enumerate(boxes)
                        if _point_in_bbox(px, py, b, scale)
                    ),
                    -1,
                )
                state.needs_redraw = True
                continue
            key = cv2.waitKeyEx(30)
            if key == -1:
                continue
            if key in (_KEY_CTRL_S, ord("S")):
                _save_corrections(state.corrections, cpath)
                continue
            norm = ord(chr(key).lower()) if 0 <= key < 128 else key
            if norm in (ord("q"), _KEY_ESC):
                break
            if norm in (ord("0"), ord("1"), ord("2"), ord("3")):
                boxes = _bboxes_for_frame(tracks_df, fi)
                if 0 <= state.selected_bbox_idx < len(boxes):
                    tid = boxes[state.selected_bbox_idx]["track_id"]
                    _apply_assignment(state.corrections, fi, tid, norm - ord("0"))
                    state.selected_bbox_idx, state.needs_redraw = -1, True
                continue
            if norm == ord("p"):
                propagate_corrections(
                    tracks_df, state.corrections, fi, fids, config.iou_threshold
                )
                state.needs_redraw = True
                continue
            nxt = _navigate(norm, state, config)
            if nxt != state.cursor:
                state.cursor, state.selected_bbox_idx, state.needs_redraw = (
                    nxt,
                    -1,
                    True,
                )
    finally:
        _save_corrections(state.corrections, cpath)
        cv2.destroyAllWindows()
    return cpath


def _save_corrections(corrections: Dict[int, Dict[int, int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({str(k): v for k, v in corrections.items()}, indent=2)
    path.write_text(text, encoding="utf-8")


def _navigate(key: int, state: _AnnotatorState, config: TrackAnnotatorConfig) -> int:
    last = len(state.display_indices) - 1
    s_sec = max(1, int(config.display_fps))
    s_min = max(1, int(config.keyframe_interval_s * config.display_fps))
    norm = ord(chr(key).lower()) if 0 <= key < 128 else key
    table = (
        (_ARROW_RIGHT | {ord("d")}, 1),
        (_ARROW_LEFT | {ord("a")}, -1),
        (_ARROW_UP | {ord("w")}, s_sec),
        (_ARROW_DOWN | {ord("s")}, -s_sec),
        ({ord("]"), ord("}"), ord("n")}, s_min),
        ({ord("["), ord("{"), ord("b")}, -s_min),
    )
    for keys, delta in table:
        if norm in keys:
            return max(0, min(state.cursor + delta, last))
    return state.cursor


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    specs = [
        ("--session-dir", str),
        ("--camera", "camera_a", str),
        ("--start-time", None, str),
        ("--end-time", None, str),
        ("--iou-threshold", 0.3, float),
        ("--keyframe-interval", 60.0, float),
        ("--display-fps", 5.0, float),
        ("--source-fps", None, float),
    ]
    return build_cli_parser(
        "video-annotate-tracks", "Interactive track ID annotator.", specs
    )


def main() -> None:
    """CLI entry point."""
    a = build_arg_parser().parse_args()
    cfg = TrackAnnotatorConfig(
        a.session_dir,
        a.camera,
        a.start_time,
        a.end_time,
        a.iou_threshold,
        a.keyframe_interval,
        a.display_fps,
        a.source_fps,
    )
    if res := run_annotator(cfg):
        print(f"\nCorrections saved to: {res}")


if __name__ == "__main__":
    main()

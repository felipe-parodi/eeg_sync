"""Render pose and track overlays onto extracted frames."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from video_analysis._common import (
    COCO17_EDGES,
    TRACK_COLORS,
    FrameVideoWriter,
    build_cli_parser,
    color_for_track,
    keypoint_name_to_index,
    parse_time,
    read_achieved_fps,
    read_frame_index,
    slice_time,
)

_TS_MATCH_TOL_S = 0.02
_parse_time = parse_time


@dataclass
class VisualizationConfig:
    """Configuration for pose+track overlay rendering."""

    camera_dir: str
    output_video: str
    input_json: str = "intermediate/inference_raw.json"
    frames_dir: str = "frames"
    output_fps: Optional[float] = None
    keypoint_conf_thresh: float = 0.0
    max_frames: Optional[int] = None
    start_frame: int = 0
    draw_bbox: bool = True
    pose_csv: Optional[str] = None
    tracks_csv: Optional[str] = None
    block_name: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None


def _dim_color(color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return tuple(int(0.4 * c + 0.6 * 170) for c in color)


def _draw_person(
    image: np.ndarray,
    person: Dict[str, object],
    keypoint_conf_thresh: float,
    draw_bbox: bool,
) -> None:
    """Draw one person's bbox and COCO-17 skeleton onto ``image``."""
    tid = int(person.get("track_id", -1))
    col = color_for_track(tid)
    bbox = person.get("bbox_xyxy", [])
    if draw_bbox and isinstance(bbox, Sequence) and len(bbox) >= 4:
        cs = [float(v) for v in bbox[:4]]
        if all(math.isfinite(v) for v in cs):
            x1, y1, x2, y2 = (int(v) for v in cs)
            cv2.rectangle(image, (x1, y1), (x2, y2), col, 2)
            lbl = f"{person.get('track_label', 'unknown')} id={tid}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(
                image, lbl, (x1, max(20, y1 - 8)), font, 0.6, col, 2, cv2.LINE_AA
            )

    parsed: List[Optional[Tuple[int, int, float, bool]]] = []
    for kp in person.get("keypoints_3d", []) or []:
        if not isinstance(kp, Sequence) or len(kp) < 2:
            parsed.append(None)
            continue
        fx, fy = float(kp[0]), float(kp[1])
        conf = float(kp[3]) if len(kp) >= 4 else 1.0
        if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(conf)):
            parsed.append(None)
            continue
        parsed.append((int(fx), int(fy), conf, bool(kp[4]) if len(kp) >= 5 else False))

    dim = _dim_color(col)
    for a_i, b_i in COCO17_EDGES:
        if a_i < len(parsed) and b_i < len(parsed):
            pa, pb = parsed[a_i], parsed[b_i]
            if (
                pa
                and pb
                and pa[2] >= keypoint_conf_thresh
                and pb[2] >= keypoint_conf_thresh
            ):
                fl = pa[3] or pb[3]
                cv2.line(image, pa[:2], pb[:2], dim if fl else col, 1 if fl else 2)
    for pt in parsed:
        if pt and pt[2] >= keypoint_conf_thresh:
            cv2.circle(
                image, pt[:2], 3, dim if pt[3] else col, 1 if pt[3] else -1, cv2.LINE_AA
            )


def _frames_from_tables(
    pose_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    ft: np.ndarray,
    fn: np.ndarray,
    fi: np.ndarray,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
) -> List[Dict[str, object]]:
    lo = -np.inf if start_s is None else start_s - 0.05
    hi = np.inf if end_s is None else end_s + 0.05
    p_win, t_win = slice_time(pose_df, lo, hi), slice_time(tracks_df, lo, hi)

    pose_map: Dict[Tuple[float, int], List[Optional[List[object]]]] = {}
    if not p_win.empty:
        fl_arr = (
            p_win["interpolated"].fillna(False).to_numpy(dtype=bool)
            if "interpolated" in p_win.columns
            else np.zeros(len(p_win), dtype=bool)
        )
        p_cols = (
            p_win["timestamp_s"].to_numpy(float),
            p_win["track_id"].to_numpy(int),
            p_win["keypoint_name"].astype(str),
            p_win["x_m"].to_numpy(float),
            p_win["y_m"].to_numpy(float),
            p_win["z_m"].to_numpy(float),
            p_win["keypoint_confidence"].to_numpy(float),
            fl_arr,
        )
        for ts, tid, kname, x, y, z, conf, fl in zip(*p_cols):
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            slots = pose_map.setdefault((float(ts), int(tid)), [None] * 17)
            entry: List[object] = [float(x), float(y), float(z), float(conf), bool(fl)]
            try:
                kidx = keypoint_name_to_index(kname)
            except ValueError:
                slots.append(entry)
                continue
            if kidx >= len(slots):
                slots.extend([None] * (kidx + 1 - len(slots)))
            slots[kidx] = entry

    tracks_map: Dict[float, List[Tuple[int, str, List[float], float]]] = {}
    if not t_win.empty:
        t_cols = (
            t_win["timestamp_s"].to_numpy(float),
            t_win["track_id"].to_numpy(int),
            t_win["track_label"].astype(str),
            t_win["bbox_x1"].to_numpy(float),
            t_win["bbox_y1"].to_numpy(float),
            t_win["bbox_x2"].to_numpy(float),
            t_win["bbox_y2"].to_numpy(float),
            t_win["track_confidence"].to_numpy(float),
        )
        for ts, tid, lbl, x1, y1, x2, y2, conf in zip(*t_cols):
            box = [float(x1), float(y1), float(x2), float(y2)]
            tracks_map.setdefault(float(ts), []).append(
                (int(tid), str(lbl), box, float(conf))
            )

    csv_ts = np.array(sorted(tracks_map), dtype=float)
    mask = np.ones(len(ft), dtype=bool)
    if start_s is not None:
        mask &= ft >= start_s
    if end_s is not None:
        mask &= ft <= end_s

    frames: List[Dict[str, object]] = []
    for img_ts, img_name, real_fidx in zip(ft[mask], fn[mask], fi[mask]):
        persons: List[Dict[str, object]] = []
        if csv_ts.size:
            pos = int(np.searchsorted(csv_ts, img_ts))
            cands = [csv_ts[c] for c in (pos - 1, pos) if 0 <= c < csv_ts.size]
            best = min(cands, key=lambda c: abs(c - img_ts)) if cands else None
            if best is not None and abs(float(best) - float(img_ts)) <= _TS_MATCH_TOL_S:
                bts = float(best)
                for tid, lbl, bbox, conf in tracks_map[bts]:
                    kps = pose_map.get((bts, tid), [])
                    persons.append(
                        {
                            "track_id": tid,
                            "track_label": lbl,
                            "bbox_xyxy": bbox,
                            "confidence": conf,
                            "keypoints_3d": kps,
                        }
                    )
        frames.append(
            {
                "frame_idx": len(frames),
                "real_frame_idx": int(real_fidx),
                "timestamp_s": float(img_ts),
                "image_name": str(img_name),
                "persons": persons,
            }
        )
    return frames


def _load_frame_index_arrays(
    frames_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = read_frame_index(frames_dir)
    if idx is not None:
        return (
            idx["timestamp_s"].to_numpy(float),
            idx["image_name"].astype(str).to_numpy(),
            idx["frame_idx"].to_numpy(int),
        )
    avail = sorted(frames_dir.glob("frame_*.jpg"))
    n = len(avail)
    return (
        np.arange(n, dtype=float),
        np.array([p.name for p in avail]),
        np.arange(n, dtype=int),
    )


def _load_frames_from_csv(
    pose_path: Path,
    tracks_path: Path,
    frames_dir: Path,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
) -> List[Dict[str, object]]:
    arrays = _load_frame_index_arrays(frames_dir)
    return _frames_from_tables(
        pd.read_csv(pose_path), pd.read_csv(tracks_path), *arrays, start_s, end_s
    )


def _render_frame_list(
    frames: List[Dict[str, object]],
    frames_dir: Path,
    config: VisualizationConfig,
    source_label: str,
) -> Dict[str, object]:
    if config.start_time:
        st = parse_time(config.start_time)
        frames = [f for f in frames if f.get("timestamp_s", 0) >= st]
    if config.end_time:
        et = parse_time(config.end_time)
        frames = [f for f in frames if f.get("timestamp_s", float("inf")) <= et]
    if config.start_frame > 0:
        frames = frames[config.start_frame :]
    if config.max_frames is not None:
        frames = frames[: config.max_frames]
    if not frames:
        raise ValueError("No frames available for rendering.")

    first_path = frames_dir / str(frames[0].get("image_name"))
    first_img = cv2.imread(str(first_path))
    if first_img is None:
        raise FileNotFoundError(f"Could not load first frame image: {first_path}")
    h, w = first_img.shape[:2]
    fps = (
        float(config.output_fps)
        if config.output_fps is not None
        else read_achieved_fps(frames_dir, default=5.0)
    )
    writer = FrameVideoWriter(Path(config.output_video), fps, w, h)
    rendered = skipped = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    try:
        for entry in frames:
            name = entry.get("image_name")
            img = cv2.imread(str(frames_dir / str(name)))
            if img is None:
                skipped += 1
                continue
            for person in entry.get("persons", []):
                _draw_person(img, person, config.keypoint_conf_thresh, config.draw_bbox)
            ts, rf = entry.get("timestamp_s"), entry.get("real_frame_idx")
            if ts is not None and rf is not None:
                info = (
                    f"{int(float(ts) // 60)}:{float(ts) % 60:04.1f} (frame {rf}) {name}"
                )
            else:
                info = f"frame={entry.get('frame_idx', '?')} {name}"
            if config.block_name:
                info = f"[{config.block_name}] {info}"
            cv2.putText(
                img, info, (20, 30), font, 0.55, (255, 255, 255), 2, cv2.LINE_AA
            )
            writer.write(img)
            rendered += 1
    finally:
        writer.release()
    return {
        "camera_dir": str(config.camera_dir),
        "source": source_label,
        "output_video": str(config.output_video),
        "rendered_frames": rendered,
        "skipped_frames": skipped,
        "output_fps": fps,
        "codec": writer.codec,
    }


def render_pose_track_video(config: VisualizationConfig) -> Dict[str, object]:
    """Render one overlay video from CSVs or inference JSON."""
    cdir = Path(config.camera_dir)
    fdir = cdir / config.frames_dir
    if not fdir.exists():
        raise FileNotFoundError(f"frames dir not found: {fdir}")
    if config.pose_csv and config.tracks_csv:
        p_path, t_path = cdir / config.pose_csv, cdir / config.tracks_csv
        for lbl, path in (("pose", p_path), ("tracks", t_path)):
            if not path.exists():
                raise FileNotFoundError(f"{lbl} CSV not found: {path}")
        st = parse_time(config.start_time) if config.start_time else None
        et = parse_time(config.end_time) if config.end_time else None
        frames = _load_frames_from_csv(p_path, t_path, fdir, st, et)
        src = f"{config.pose_csv} + {config.tracks_csv}"
    else:
        inf = cdir / config.input_json
        if not inf.exists():
            raise FileNotFoundError(f"inference JSON not found: {inf}")
        frames = json.loads(inf.read_text(encoding="utf-8")).get("frames", [])
        src = str(inf)
    return _render_frame_list(frames, fdir, config, src)


def render_pose_track_videos(
    config: VisualizationConfig, windows: Sequence[Tuple[str, str, str, Optional[str]]]
) -> List[Dict[str, object]]:
    """Render multiple ``(output_video, start_time, end_time, block_name)`` clips reading CSVs once."""
    cdir = Path(config.camera_dir)
    fdir = cdir / config.frames_dir
    if not fdir.exists():
        raise FileNotFoundError(f"frames dir not found: {fdir}")
    if config.pose_csv and config.tracks_csv:
        pdf = pd.read_csv(cdir / config.pose_csv)
        tdf = pd.read_csv(cdir / config.tracks_csv)
        arrs = _load_frame_index_arrays(fdir)
        src = f"{config.pose_csv} + {config.tracks_csv}"
        out = []
        for o, s, e, b in windows:
            fr = _frames_from_tables(pdf, tdf, *arrs, parse_time(s), parse_time(e))
            cfg = replace(
                config, output_video=o, start_time=s, end_time=e, block_name=b
            )
            out.append(_render_frame_list(fr, fdir, cfg, src))
        return out
    return [
        render_pose_track_video(
            replace(config, output_video=o, start_time=s, end_time=e, block_name=b)
        )
        for o, s, e, b in windows
    ]


def _parse_window_spec(spec: str) -> Tuple[str, str, str, Optional[str]]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) not in (3, 4):
        raise ValueError(f"Invalid --window spec {spec!r}")
    return (
        parts[0],
        parts[1],
        parts[2],
        (parts[3] if len(parts) == 4 and parts[3] else None),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for video-visualize."""
    specs = [
        ("--camera-dir", str),
        ("--output-video", None, str),
        ("--input-json", "intermediate/inference_raw.json", str),
        ("--frames-dir", "frames", str),
        ("--output-fps", None, float),
        ("--keypoint-conf-thresh", 0.0, float),
        ("--max-frames", None, int),
        ("--start-frame", 0, int),
        ("--draw-bbox", {"action": argparse.BooleanOptionalAction, "default": True}),
        ("--pose-csv", None, str),
        ("--tracks-csv", None, str),
        ("--block-name", None, str),
        ("--start-time", None, str),
        ("--end-time", None, str),
        ("--window", {"action": "append", "default": None}),
    ]
    return build_cli_parser("video-visualize", "Render track IDs and 2D poses.", specs)


def main() -> None:
    """CLI entry point for video-visualize."""
    a = build_arg_parser().parse_args()
    windows = [_parse_window_spec(w) for w in a.window] if a.window else []
    if not windows and not a.output_video:
        raise SystemExit("Either --output-video or at least one --window is required.")
    kw = {k: v for k, v in vars(a).items() if k != "window"}
    kw["output_video"] = a.output_video or windows[0][0]
    cfg = VisualizationConfig(**kw)
    res = (
        render_pose_track_videos(cfg, windows)
        if windows
        else render_pose_track_video(cfg)
    )
    print(json.dumps(res, indent=2))


__all__ = [
    "COCO17_EDGES",
    "TRACK_COLORS",
    "VisualizationConfig",
    "_draw_person",
    "build_arg_parser",
    "main",
    "render_pose_track_video",
    "render_pose_track_videos",
]

if __name__ == "__main__":
    main()

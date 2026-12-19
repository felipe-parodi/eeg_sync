"""Render pose and track overlays onto extracted frames."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

TIMESTAMP_MATCH_TOLERANCE_S = 0.02
DEFAULT_FALLBACK_FPS = 5.0

COCO17_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

TRACK_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 128, 255),  # orange in BGR (person_00)
    1: (255, 160, 0),  # blue in BGR (person_01)
    2: (0, 220, 0),  # green in BGR (person_02)
    3: (180, 0, 255),  # purple in BGR (person_03)
}


@dataclass
class VisualizationConfig:
    """Configuration for pose+track overlay rendering."""

    camera_dir: str
    output_video: str
    input_json: str = "intermediate/inference_raw.json"
    frames_dir: str = "frames"
    output_fps: Optional[float] = None
    # Draw every keypoint by default. Smoothing/interpolation has already
    # updated positions, and filled keypoints are flagged and drawn muted, so
    # gating on the (stale) detector confidence would needlessly hide joints.
    keypoint_conf_thresh: float = 0.0
    max_frames: Optional[int] = None
    start_frame: int = 0
    draw_bbox: bool = True
    pose_csv: Optional[str] = None
    tracks_csv: Optional[str] = None
    block_name: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None


def _parse_time(time_str: str) -> float:
    """Parse ``MM:SS`` or ``MM:SS.ff`` or ``HH:MM:SS`` to seconds."""
    parts = time_str.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"Cannot parse time: {time_str!r}")


def _color_for_track(track_id: int) -> Tuple[int, int, int]:
    return TRACK_COLORS.get(track_id, (180, 180, 180))


def _dim_color(color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Blend a track color toward light gray for filled (interpolated) joints."""
    return tuple(int(0.4 * channel + 0.6 * 170) for channel in color)


def _keypoint_name_to_index(name: str) -> Optional[int]:
    """Parse ``kp_NNN`` into its 0-based COCO keypoint index, else None."""
    if isinstance(name, str) and name.startswith("kp_"):
        try:
            idx = int(name[3:])
            return idx if idx >= 0 else None
        except ValueError:
            return None
    return None


def _resolve_output_fps(frames_dir: Path, configured_fps: Optional[float]) -> float:
    """Resolve output FPS from explicit config, extraction_info.json, or fallback."""
    if (
        configured_fps is not None
        and math.isfinite(configured_fps)
        and configured_fps > 0
    ):
        return float(configured_fps)
    info_path = frames_dir / "extraction_info.json"
    if info_path.is_file():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            for key in ("achieved_frame_rate", "achieved_fps", "target_fps", "fps"):
                val = info.get(key)
                if val is not None:
                    fps = float(val)
                    if math.isfinite(fps) and fps > 0:
                        return fps
        except Exception:
            pass
    index_path = frames_dir / "frame_index.csv"
    if index_path.is_file():
        try:
            index = pd.read_csv(index_path)
            if "timestamp_s" in index.columns and len(index) > 1:
                ts = np.unique(index["timestamp_s"].to_numpy(dtype=float))
                diffs = np.diff(ts)
                diffs = diffs[diffs > 1e-6]
                if diffs.size > 0:
                    fps = 1.0 / float(np.median(diffs))
                    if math.isfinite(fps) and fps > 0:
                        return fps
        except Exception:
            pass
    return DEFAULT_FALLBACK_FPS


class _VideoFrameWriter:
    """Write BGR frames to H.264 MP4 via ffmpeg, falling back to OpenCV mp4v."""

    def __init__(self, output_path: Path, width: int, height: int, fps: float) -> None:
        self.output_path = output_path
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._cv_writer: Optional[Any] = None
        self.codec = "mp4v"

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps:.6f}",
                "-i",
                "-",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self.codec = "libx264"
                return
            except OSError:
                self._proc = None

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer at: {output_path}")
        self._cv_writer = writer

    def write(self, image: np.ndarray) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(image).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(image)

    def close(self) -> None:
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            if proc.stderr is not None:
                proc.stderr.close()
            rc = proc.wait()
            if rc != 0:
                msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"ffmpeg failed writing {self.output_path} (exit {rc}): {msg}"
                )
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _draw_person(
    image,
    person: Dict[str, object],
    keypoint_conf_thresh: float,
    draw_bbox: bool,
) -> None:
    track_id = int(person.get("track_id", -1))
    track_label = str(person.get("track_label", "unknown"))
    color = _color_for_track(track_id)

    bbox = person.get("bbox_xyxy", [])
    if draw_bbox and isinstance(bbox, Sequence) and len(bbox) >= 4:
        vals = [float(value) for value in bbox[:4]]
        if all(math.isfinite(v) for v in vals):
            x1, y1, x2, y2 = [int(v) for v in vals]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{track_label} id={track_id}"
            cv2.putText(
                image,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

    keypoints = person.get("keypoints_3d", [])
    # Each parsed point is (x, y, conf, filled). ``filled`` marks a keypoint
    # whose position was interpolated/infilled rather than observed; it is
    # drawn muted (hollow dot, thin dimmed bone) so a complete skeleton is
    # shown while observed vs filled stays distinguishable.
    parsed_points: List[Optional[Tuple[int, int, float, bool]]] = []
    for keypoint in keypoints:
        if keypoint is None or not isinstance(keypoint, Sequence) or len(keypoint) < 2:
            parsed_points.append(None)
            continue
        fx = float(keypoint[0])
        fy = float(keypoint[1])
        if not (math.isfinite(fx) and math.isfinite(fy)):
            parsed_points.append(None)
            continue
        conf = float(keypoint[3]) if len(keypoint) >= 4 else 1.0
        if not math.isfinite(conf):
            conf = 0.0
        filled = bool(keypoint[4]) if len(keypoint) >= 5 else False
        parsed_points.append((int(fx), int(fy), conf, filled))

    for edge_start, edge_end in COCO17_EDGES:
        if edge_start >= len(parsed_points) or edge_end >= len(parsed_points):
            continue
        point_a = parsed_points[edge_start]
        point_b = parsed_points[edge_end]
        if point_a is None or point_b is None:
            continue
        if point_a[2] < keypoint_conf_thresh or point_b[2] < keypoint_conf_thresh:
            continue
        edge_filled = point_a[3] or point_b[3]
        cv2.line(
            image,
            (point_a[0], point_a[1]),
            (point_b[0], point_b[1]),
            _dim_color(color) if edge_filled else color,
            1 if edge_filled else 2,
        )

    for point in parsed_points:
        if point is None or point[2] < keypoint_conf_thresh:
            continue
        if point[3]:
            # Filled: hollow, dimmed dot.
            cv2.circle(
                image,
                (point[0], point[1]),
                3,
                _dim_color(color),
                thickness=1,
                lineType=cv2.LINE_AA,
            )
        else:
            cv2.circle(
                image,
                (point[0], point[1]),
                3,
                color,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )


def _load_frames_from_csv(
    pose_path: Path,
    tracks_path: Path,
    frames_dir: Path,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
) -> List[Dict[str, object]]:
    """Build frame entries from pose + tracks CSVs (same format as JSON loader).

    Uses frame_index.csv (written by the frame extractor) to correctly map
    CSV timestamps to physical frame images. This is necessary because
    interpolation renumbers frame_idx, breaking the original file numbering.

    ``start_s``/``end_s`` limit the work to one clip: a portal overlay renders
    30 s, and building entries for a whole session made each clip take ~9 s.
    """
    pose_df = pd.read_csv(pose_path)
    tracks_df = pd.read_csv(tracks_path)
    # Nearest-timestamp matching looks at most TIMESTAMP_MATCH_TOLERANCE_S away,
    # so CSV rows further than that outside the window can never be used.
    lo = -np.inf if start_s is None else start_s - TIMESTAMP_MATCH_TOLERANCE_S
    hi = np.inf if end_s is None else end_s + TIMESTAMP_MATCH_TOLERANCE_S
    pose_df = pose_df[(pose_df["timestamp_s"] >= lo) & (pose_df["timestamp_s"] <= hi)]
    tracks_df = tracks_df[
        (tracks_df["timestamp_s"] >= lo) & (tracks_df["timestamp_s"] <= hi)
    ]
    pose_by_ts = {ts: rows for ts, rows in pose_df.groupby("timestamp_s")}
    tracks_by_ts = {ts: rows for ts, rows in tracks_df.groupby("timestamp_s")}

    # Build timestamp → image_name map from frame_index.csv.
    frame_index_path = frames_dir / "frame_index.csv"
    if frame_index_path.exists():
        frame_index = pd.read_csv(frame_index_path)
        frame_timestamps = frame_index["timestamp_s"].values.astype(float)
        frame_image_names = frame_index["image_name"].values
    else:
        # Fallback: assume 1-indexed files match frame_idx directly.
        available = sorted(frames_dir.glob("frame_*.jpg"))
        frame_timestamps = np.arange(len(available), dtype=float)
        frame_image_names = np.array([p.name for p in available])

    # For each frame image timestamp, find the nearest CSV timestamp.
    csv_timestamps = sorted(tracks_df["timestamp_s"].unique())
    csv_ts_array = np.array(csv_timestamps, dtype=float)

    # Also track real frame_idx from frame_index.csv.
    if frame_index_path.exists():
        frame_real_indices = frame_index["frame_idx"].values.astype(int)
    else:
        frame_real_indices = np.arange(len(frame_timestamps), dtype=int)
    in_window = np.ones(len(frame_timestamps), dtype=bool)
    if start_s is not None:
        in_window &= frame_timestamps >= start_s
    if end_s is not None:
        in_window &= frame_timestamps <= end_s
    frame_timestamps = frame_timestamps[in_window]
    frame_image_names = frame_image_names[in_window]
    frame_real_indices = frame_real_indices[in_window]

    frames: List[Dict[str, object]] = []
    for img_ts, img_name, real_fidx in zip(
        frame_timestamps, frame_image_names, frame_real_indices
    ):
        # A frame with nobody tracked within TIMESTAMP_MATCH_TOLERANCE_S is
        # still rendered raw so the check clip shows the gap honestly instead
        # of smearing a stale skeleton across dropouts.
        persons: List[Dict[str, object]] = []
        if len(csv_ts_array):
            nearest_idx = int(np.argmin(np.abs(csv_ts_array - img_ts)))
            nearest_ts = csv_ts_array[nearest_idx]
            near = abs(nearest_ts - img_ts) <= TIMESTAMP_MATCH_TOLERANCE_S
        else:
            near = False
        t_rows = tracks_by_ts[nearest_ts] if near else tracks_df.iloc[0:0]
        p_rows = pose_by_ts.get(nearest_ts, pose_df.iloc[0:0]) if near else None
        for _, t_row in t_rows.iterrows():
            tid = int(t_row["track_id"])
            person_pose = p_rows[p_rows["track_id"] == tid]
            has_interp = "interpolated" in person_pose.columns
            keypoints_3d: List[Optional[List[object]]] = [None] * 17
            for r in person_pose.itertuples(index=False):
                kp_idx = _keypoint_name_to_index(str(r.keypoint_name))
                if kp_idx is None:
                    continue
                x_val = float(r.x_m)
                y_val = float(r.y_m)
                z_val = float(r.z_m)
                conf_val = float(r.keypoint_confidence)
                if not (math.isfinite(x_val) and math.isfinite(y_val)):
                    continue
                if not math.isfinite(z_val):
                    z_val = 0.0
                if not math.isfinite(conf_val):
                    conf_val = 0.0
                if kp_idx >= len(keypoints_3d):
                    keypoints_3d.extend([None] * (kp_idx - len(keypoints_3d) + 1))
                keypoints_3d[kp_idx] = [
                    x_val,
                    y_val,
                    z_val,
                    conf_val,
                    bool(r.interpolated) if has_interp else False,
                ]
            persons.append(
                {
                    "track_id": tid,
                    "track_label": str(t_row["track_label"]),
                    "bbox_xyxy": [
                        float(t_row["bbox_x1"]),
                        float(t_row["bbox_y1"]),
                        float(t_row["bbox_x2"]),
                        float(t_row["bbox_y2"]),
                    ],
                    "confidence": float(t_row["track_confidence"]),
                    "keypoints_3d": keypoints_3d,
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


def render_pose_track_video(config: VisualizationConfig) -> Dict[str, object]:
    camera_dir = Path(config.camera_dir)
    inference_path = camera_dir / config.input_json
    frames_dir = camera_dir / config.frames_dir
    output_path = Path(config.output_video)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not frames_dir.exists():
        raise FileNotFoundError(f"frames dir not found: {frames_dir}")

    if config.pose_csv and config.tracks_csv:
        pose_path = camera_dir / config.pose_csv
        tracks_path = camera_dir / config.tracks_csv
        if not pose_path.exists():
            raise FileNotFoundError(f"pose CSV not found: {pose_path}")
        if not tracks_path.exists():
            raise FileNotFoundError(f"tracks CSV not found: {tracks_path}")
        frames = _load_frames_from_csv(
            pose_path,
            tracks_path,
            frames_dir,
            start_s=_parse_time(config.start_time) if config.start_time else None,
            end_s=_parse_time(config.end_time) if config.end_time else None,
        )
        source_label = f"{config.pose_csv} + {config.tracks_csv}"
    else:
        if not inference_path.exists():
            raise FileNotFoundError(f"inference JSON not found: {inference_path}")
        payload = json.loads(inference_path.read_text(encoding="utf-8"))
        frames = payload.get("frames", [])
        source_label = str(inference_path)
    # Filter by time range (applied before start_frame/max_frames slicing).
    if config.start_time:
        start_s = _parse_time(config.start_time)
        frames = [f for f in frames if f.get("timestamp_s", 0) >= start_s]
    if config.end_time:
        end_s = _parse_time(config.end_time)
        frames = [f for f in frames if f.get("timestamp_s", float("inf")) <= end_s]

    if config.start_frame > 0:
        frames = frames[config.start_frame :]
    if config.max_frames is not None:
        frames = frames[: config.max_frames]
    if not frames:
        raise ValueError("No frames available for rendering.")

    first_image_name = frames[0].get("image_name")
    first_image = cv2.imread(str(frames_dir / str(first_image_name)))
    if first_image is None:
        raise FileNotFoundError(
            f"Could not load first frame image: {frames_dir / str(first_image_name)}"
        )
    height, width = first_image.shape[:2]
    output_fps = _resolve_output_fps(frames_dir, config.output_fps)

    writer = _VideoFrameWriter(output_path, width, height, output_fps)

    rendered = 0
    skipped = 0
    try:
        for frame_entry in frames:
            image_name = frame_entry.get("image_name")
            frame_path = frames_dir / str(image_name)
            image = cv2.imread(str(frame_path))
            if image is None:
                skipped += 1
                continue

            for person in frame_entry.get("persons", []):
                _draw_person(
                    image=image,
                    person=person,
                    keypoint_conf_thresh=config.keypoint_conf_thresh,
                    draw_bbox=config.draw_bbox,
                )

            # Build overlay text with actual timestamp when available.
            ts = frame_entry.get("timestamp_s")
            real_fidx = frame_entry.get("real_frame_idx")
            if ts is not None:
                mins = int(float(ts) // 60)
                secs = float(ts) % 60
                ts_str = f"{mins}:{secs:04.1f}"
            else:
                ts_str = None

            if ts_str and real_fidx is not None:
                info = f"{ts_str} (frame {real_fidx}) {image_name}"
            else:
                info = f"frame={frame_entry.get('frame_idx', '?')} {image_name}"

            if config.block_name:
                info = f"[{config.block_name}] {info}"

            cv2.putText(
                image,
                info,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(image)
            rendered += 1

            if rendered % 200 == 0:
                print(f"[video-visualize] rendered {rendered} frames")
    finally:
        writer.close()

    summary = {
        "camera_dir": str(camera_dir),
        "source": source_label,
        "output_video": str(output_path),
        "rendered_frames": rendered,
        "skipped_frames": skipped,
        "output_fps": output_fps,
        "codec": writer.codec,
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-visualize",
        description="Render track IDs and 2D poses onto extracted frames.",
    )
    parser.add_argument("--camera-dir", required=True, type=str)
    parser.add_argument("--output-video", required=True, type=str)
    parser.add_argument(
        "--input-json", default="intermediate/inference_raw.json", type=str
    )
    parser.add_argument("--frames-dir", default="frames", type=str)
    parser.add_argument(
        "--output-fps",
        default=None,
        type=float,
        help="Output video FPS (default: read from frames/extraction_info.json or 5.0).",
    )
    parser.add_argument("--keypoint-conf-thresh", default=0.0, type=float)
    parser.add_argument("--max-frames", default=None, type=int)
    parser.add_argument("--start-frame", default=0, type=int)
    parser.add_argument(
        "--draw-bbox", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--pose-csv",
        default=None,
        type=str,
        help="Pose CSV file (relative to camera-dir) to use instead of JSON.",
    )
    parser.add_argument(
        "--tracks-csv",
        default=None,
        type=str,
        help="Tracks CSV file (relative to camera-dir) to use instead of JSON.",
    )
    parser.add_argument(
        "--block-name",
        default=None,
        type=str,
        help="Block name to display in overlay (e.g. 'grocery').",
    )
    parser.add_argument(
        "--start-time",
        default=None,
        type=str,
        help="Start time filter (MM:SS or MM:SS.ff). Only render frames at or after this time.",
    )
    parser.add_argument(
        "--end-time",
        default=None,
        type=str,
        help="End time filter (MM:SS or MM:SS.ff). Only render frames at or before this time.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = VisualizationConfig(
        camera_dir=args.camera_dir,
        output_video=args.output_video,
        input_json=args.input_json,
        frames_dir=args.frames_dir,
        output_fps=args.output_fps,
        keypoint_conf_thresh=args.keypoint_conf_thresh,
        max_frames=args.max_frames,
        start_frame=args.start_frame,
        draw_bbox=args.draw_bbox,
        pose_csv=args.pose_csv,
        tracks_csv=args.tracks_csv,
        block_name=args.block_name,
        start_time=args.start_time,
        end_time=args.end_time,
    )
    summary = render_pose_track_video(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

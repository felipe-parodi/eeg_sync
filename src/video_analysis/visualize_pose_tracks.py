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

VALID_VISIBILITY_MODES = frozenset({"clean", "debug"})
HYSTERESIS_BAND = 0.04
DEBUG_OCCLUDED_ALPHA = 0.25

# Per-region (v_min, v_full) display thresholds for visually honest overlays.
_HEAD_TORSO_KPS = frozenset({0, 1, 2, 3, 4, 5, 6, 11, 12})
_ARM_KPS = frozenset({7, 8, 9, 10})
_LOWER_LIMB_KPS = frozenset({13, 14, 15, 16})


def region_visibility_thresholds(kp_idx: int) -> Tuple[float, float]:
    """Return ``(v_min, v_full)`` visibility display thresholds for a COCO-17 joint."""
    if kp_idx in _HEAD_TORSO_KPS:
        return (0.25, 0.55)
    if kp_idx in _ARM_KPS:
        return (0.30, 0.60)
    if kp_idx in _LOWER_LIMB_KPS:
        return (0.40, 0.70)
    return (0.30, 0.60)


@dataclass
class VisualizationConfig:
    """Configuration for pose+track overlay rendering."""

    camera_dir: str
    output_video: str
    input_json: str = "intermediate/inference_raw.json"
    frames_dir: str = "frames"
    output_fps: Optional[float] = None
    # ``None`` uses per-region visibility thresholds in ``visibility_mode``;
    # passing an explicit float (e.g. ``0.0``) overrides with a flat threshold.
    keypoint_conf_thresh: Optional[float] = None
    visibility_mode: str = "clean"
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


def _blend_roi(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    alpha: float,
    draw_fn: Any,
) -> None:
    """Draw onto a tight ROI copy and alpha-composite back onto ``image``."""
    h, w = image.shape[:2]
    rx1 = max(0, min(x1, x2))
    ry1 = max(0, min(y1, y2))
    rx2 = min(w, max(x1, x2) + 1)
    ry2 = min(h, max(y1, y2) + 1)
    if rx2 <= rx1 or ry2 <= ry1:
        return
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return
    if a >= 0.999:
        draw_fn(image, 0, 0)
        return
    roi = image[ry1:ry2, rx1:rx2]
    overlay = roi.copy()
    draw_fn(overlay, rx1, ry1)
    cv2.addWeighted(overlay, a, roi, 1.0 - a, 0.0, dst=roi)


def _draw_dashed_line(
    image: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    *,
    dash_len: int = 8,
    gap_len: int = 8,
    line_type: int = cv2.LINE_AA,
) -> None:
    """Draw an anti-aliased dashed line segment between ``pt1`` and ``pt2``."""
    dx = float(pt2[0] - pt1[0])
    dy = float(pt2[1] - pt1[1])
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    eff_dash = max(1, int(dash_len))
    # Keep gaps wide enough that thickness round caps + LINE_AA stay crisp.
    eff_gap = max(int(gap_len), 4 + 2 * int(thickness))
    stride = eff_dash + eff_gap
    s = 0.0
    while s < dist:
        s_end = min(s + float(eff_dash), dist)
        t0 = s / dist
        t1 = s_end / dist
        p0 = (int(round(pt1[0] + dx * t0)), int(round(pt1[1] + dy * t0)))
        p1 = (int(round(pt1[0] + dx * t1)), int(round(pt1[1] + dy * t1)))
        cv2.line(image, p0, p1, color, thickness, lineType=line_type)
        s += float(stride)


def _trim_segment_for_hollow_rings(
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    trim_start: float,
    trim_end: float,
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Shorten a line segment away from hollow-ring endpoints so ring centers stay open."""
    dx = float(pt2[0] - pt1[0])
    dy = float(pt2[1] - pt1[1])
    dist = math.hypot(dx, dy)
    if dist <= trim_start + trim_end + 1.0:
        return None
    ux, uy = dx / dist, dy / dist
    p1 = (int(round(pt1[0] + ux * trim_start)), int(round(pt1[1] + uy * trim_start)))
    p2 = (int(round(pt2[0] - ux * trim_end)), int(round(pt2[1] - uy * trim_end)))
    return p1, p2


def _draw_dashed_rectangle(
    image: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    *,
    dash_len: int = 8,
    gap_len: int = 8,
    line_type: int = cv2.LINE_AA,
) -> None:
    """Draw an anti-aliased dashed rectangle."""
    x1, y1 = pt1
    x2, y2 = pt2
    _draw_dashed_line(
        image,
        (x1, y1),
        (x2, y1),
        color,
        thickness,
        dash_len=dash_len,
        gap_len=gap_len,
        line_type=line_type,
    )
    _draw_dashed_line(
        image,
        (x2, y1),
        (x2, y2),
        color,
        thickness,
        dash_len=dash_len,
        gap_len=gap_len,
        line_type=line_type,
    )
    _draw_dashed_line(
        image,
        (x2, y2),
        (x1, y2),
        color,
        thickness,
        dash_len=dash_len,
        gap_len=gap_len,
        line_type=line_type,
    )
    _draw_dashed_line(
        image,
        (x1, y2),
        (x1, y1),
        color,
        thickness,
        dash_len=dash_len,
        gap_len=gap_len,
        line_type=line_type,
    )


def _draw_label_pill(
    image: np.ndarray,
    text: str,
    org: Tuple[int, int],
    color: Tuple[int, int, int],
    *,
    font_scale: float = 0.55,
    thickness: int = 1,
    bg_color: Tuple[int, int, int] = (20, 20, 20),
    bg_alpha: float = 0.72,
    pad_x: int = 5,
    pad_y: int = 3,
) -> None:
    """Draw readable anti-aliased text over a semi-transparent dark pill."""
    h, w = image.shape[:2]
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    pill_w = tw + 2 * pad_x
    pill_h = th + baseline + 2 * pad_y

    bx1 = int(org[0])
    by2 = int(org[1]) + baseline + pad_y
    by1 = by2 - pill_h
    bx2 = bx1 + pill_w

    # Keep pill inside frame bounds.
    if bx2 > w:
        shift = bx2 - w
        bx1 -= shift
        bx2 -= shift
    if bx1 < 0:
        bx2 -= bx1
        bx1 = 0
    if by1 < 0:
        by2 -= by1
        by1 = 0
    if by2 > h:
        shift = by2 - h
        by1 = max(0, by1 - shift)
        by2 = h

    rx1 = max(0, bx1)
    ry1 = max(0, by1)
    rx2 = min(w, bx2)
    ry2 = min(h, by2)
    if rx2 > rx1 and ry2 > ry1:
        roi = image[ry1:ry2, rx1:rx2]
        overlay = np.empty_like(roi)
        overlay[:] = bg_color
        a = float(np.clip(bg_alpha, 0.0, 1.0))
        cv2.addWeighted(overlay, a, roi, 1.0 - a, 0.0, dst=roi)

    text_x = max(0, bx1 + pad_x)
    text_y = min(h - 1, by1 + pad_y + th)
    cv2.putText(
        image,
        text,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _alpha_ramp(score: float, v_min: float, v_full: float) -> Tuple[float, float]:
    """Map visibility score to ``(t, alpha)`` where ``alpha = 0.30 + 0.70 * t``."""
    denom = max(float(v_full) - float(v_min), 1e-6)
    t = float(np.clip((float(score) - float(v_min)) / denom, 0.0, 1.0))
    return t, 0.30 + 0.70 * t


def draw_person_pose(
    image: np.ndarray,
    person: Dict[str, object],
    *,
    visibility_mode: str = "clean",
    keypoint_conf_thresh: Optional[float] = None,
    draw_bbox: bool = True,
    visibility_state: Optional[Dict[Tuple[int, int], bool]] = None,
) -> Dict[Tuple[int, int], bool]:
    """Render one person's bounding box, track label pill, and visibility-honest skeleton.

    Args:
        image: Target BGR frame (modified in-place).
        person: Person dict containing ``track_id``, ``track_label``, optional
            ``bbox_xyxy``, ``interpolated`` (track-level), ``keypoints_3d``, and
            optional ``visibility_scores`` / ``vis_states`` parallel lists.
        visibility_mode: ``"clean"`` (hide occluded joints by default) or
            ``"debug"`` (also render hidden/occluded joints as faint dashed
            bones and hollow rings at ``alpha=0.25``).
        keypoint_conf_thresh: Optional flat threshold overriding per-region
            gating (pass ``0.0`` to draw all finite joints including zero-conf).
        draw_bbox: Whether to draw the bounding box and label pill.
        visibility_state: Optional mutable dict ``{(track_id, kp_idx): bool}``
            carrying 1-frame render hysteresis display state across frames.

    Returns:
        The updated visibility state dict.
    """
    if visibility_mode not in VALID_VISIBILITY_MODES:
        raise ValueError(
            f"Unsupported visibility_mode {visibility_mode!r}; "
            f"expected one of {sorted(VALID_VISIBILITY_MODES)}."
        )

    state: Dict[Tuple[int, int], bool] = (
        visibility_state if visibility_state is not None else {}
    )
    track_id = int(person.get("track_id", -1))
    track_label = str(person.get("track_label", "unknown"))
    color = _color_for_track(track_id)
    track_interpolated = bool(person.get("interpolated", False))

    bbox = person.get("bbox_xyxy", [])
    if draw_bbox and isinstance(bbox, Sequence) and len(bbox) >= 4:
        vals = [float(value) for value in bbox[:4]]
        if all(math.isfinite(v) for v in vals):
            x1, y1, x2, y2 = [int(v) for v in vals]
            if track_interpolated:
                _draw_dashed_rectangle(
                    image, (x1, y1), (x2, y2), color, thickness=2, line_type=cv2.LINE_AA
                )
            else:
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
            label = f"{track_label} id={track_id}"
            _draw_label_pill(
                image,
                label,
                (x1, max(16, y1 - 10)),
                color,
                font_scale=0.55,
                thickness=1,
            )

    keypoints = person.get("keypoints_3d", [])
    vis_scores_opt = person.get("visibility_scores")
    vis_states_opt = person.get("vis_states")

    # Parsed per-joint record: (x, y, score, filled, vis_state)
    parsed_points: List[Optional[Tuple[int, int, float, bool, Optional[str]]]] = []
    for k_idx, keypoint in enumerate(keypoints):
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

        score = conf
        if (
            isinstance(vis_scores_opt, Sequence)
            and k_idx < len(vis_scores_opt)
            and vis_scores_opt[k_idx] is not None
        ):
            v_cand = float(vis_scores_opt[k_idx])
            score = v_cand if math.isfinite(v_cand) else 0.0
        elif len(keypoint) >= 6 and keypoint[5] is not None:
            v_cand = float(keypoint[5])
            score = v_cand if math.isfinite(v_cand) else 0.0

        v_state: Optional[str] = None
        if (
            isinstance(vis_states_opt, Sequence)
            and k_idx < len(vis_states_opt)
            and vis_states_opt[k_idx] is not None
        ):
            v_state = str(vis_states_opt[k_idx])
        elif len(keypoint) >= 7 and keypoint[6] is not None:
            v_state = str(keypoint[6])

        parsed_points.append((int(fx), int(fy), score, filled, v_state))

    n_kps = len(parsed_points)
    clean_visible: List[bool] = [False] * n_kps
    joint_t: List[float] = [0.0] * n_kps
    joint_alpha: List[float] = [0.30] * n_kps

    for k_idx, pt in enumerate(parsed_points):
        if pt is None:
            state.pop((track_id, k_idx), None)
            continue
        _, _, score, filled, v_state = pt
        if keypoint_conf_thresh is not None:
            v_min = float(keypoint_conf_thresh)
            v_full = min(1.0, max(v_min + 0.30, 0.55))
            is_vis = score >= v_min
            t_val, alpha_val = _alpha_ramp(score, v_min, v_full)
            clean_visible[k_idx] = is_vis
            joint_t[k_idx] = t_val
            joint_alpha[k_idx] = alpha_val
            state[(track_id, k_idx)] = is_vis
            continue

        v_min, v_full = region_visibility_thresholds(k_idx)
        t_val, alpha_val = _alpha_ramp(score, v_min, v_full)
        joint_t[k_idx] = t_val
        joint_alpha[k_idx] = alpha_val

        key = (track_id, k_idx)
        if v_state in {"occluded", "out_of_frame"}:
            clean_visible[k_idx] = False
            state[key] = False
        elif v_state == "inferred" or (filled and v_state is None):
            # Short <=1 s bridged keypoint: draw dashed + hollow dot in clean mode.
            clean_visible[k_idx] = True
        else:
            if key in state:
                if state[key]:
                    is_vis = score >= (v_min - HYSTERESIS_BAND)
                else:
                    is_vis = score >= (v_min + HYSTERESIS_BAND)
            else:
                is_vis = score >= v_min
            clean_visible[k_idx] = is_vis
            state[key] = is_vis

    # Debug layer (drawn underneath clean layer at alpha=0.25).
    if visibility_mode == "debug":
        has_hidden = any(
            pt is not None and not clean_visible[k_idx]
            for k_idx, pt in enumerate(parsed_points)
        )
        if has_hidden:
            debug_layer = image.copy()
            for edge_start, edge_end in COCO17_EDGES:
                if edge_start >= n_kps or edge_end >= n_kps:
                    continue
                pt_a = parsed_points[edge_start]
                pt_b = parsed_points[edge_end]
                if pt_a is None or pt_b is None:
                    continue
                if clean_visible[edge_start] and clean_visible[edge_end]:
                    continue
                trimmed = _trim_segment_for_hollow_rings(
                    (pt_a[0], pt_a[1]),
                    (pt_b[0], pt_b[1]),
                    trim_start=4.0 if not clean_visible[edge_start] else 0.0,
                    trim_end=4.0 if not clean_visible[edge_end] else 0.0,
                )
                if trimmed is None:
                    continue
                _draw_dashed_line(
                    debug_layer,
                    trimmed[0],
                    trimmed[1],
                    color,
                    thickness=1,
                    dash_len=6,
                    gap_len=6,
                    line_type=cv2.LINE_AA,
                )
            for k_idx, pt in enumerate(parsed_points):
                if pt is None or clean_visible[k_idx]:
                    continue
                cv2.circle(
                    debug_layer,
                    (pt[0], pt[1]),
                    3,
                    color,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
            cv2.addWeighted(
                debug_layer,
                DEBUG_OCCLUDED_ALPHA,
                image,
                1.0 - DEBUG_OCCLUDED_ALPHA,
                0.0,
                dst=image,
            )

    # Clean layer: anti-aliased alpha-composited bones (dashed if bridged).
    for edge_start, edge_end in COCO17_EDGES:
        if edge_start >= n_kps or edge_end >= n_kps:
            continue
        point_a = parsed_points[edge_start]
        point_b = parsed_points[edge_end]
        if point_a is None or point_b is None:
            continue
        if not (clean_visible[edge_start] and clean_visible[edge_end]):
            continue
        a_hollow = point_a[3] or point_a[4] == "inferred"
        b_hollow = point_b[3] or point_b[4] == "inferred"
        edge_filled = a_hollow or b_hollow
        v_edge = min(point_a[2], point_b[2])
        if keypoint_conf_thresh is not None:
            e_min = float(keypoint_conf_thresh)
            e_full = min(1.0, max(e_min + 0.30, 0.55))
            _, edge_alpha = _alpha_ramp(v_edge, e_min, e_full)
        else:
            t_edge = min(joint_t[edge_start], joint_t[edge_end])
            edge_alpha = 0.30 + 0.70 * t_edge

        edge_color = _dim_color(color) if edge_filled else color
        edge_thick = 1 if edge_filled else 2
        pad = edge_thick + 4
        if edge_filled:
            trimmed = _trim_segment_for_hollow_rings(
                (point_a[0], point_a[1]),
                (point_b[0], point_b[1]),
                trim_start=4.0 if a_hollow else 0.0,
                trim_end=4.0 if b_hollow else 0.0,
            )
            if trimmed is None:
                continue
            (ax, ay), (bx, by) = trimmed
        else:
            ax, ay = point_a[0], point_a[1]
            bx, by = point_b[0], point_b[1]

        def _paint_edge(
            canvas: np.ndarray,
            ox: int,
            oy: int,
            *,
            _ax: int = ax,
            _ay: int = ay,
            _bx: int = bx,
            _by: int = by,
            _col: Tuple[int, int, int] = edge_color,
            _th: int = edge_thick,
            _dashed: bool = edge_filled,
        ) -> None:
            p1 = (_ax - ox, _ay - oy)
            p2 = (_bx - ox, _by - oy)
            if _dashed:
                _draw_dashed_line(
                    canvas,
                    p1,
                    p2,
                    _col,
                    _th,
                    dash_len=6,
                    gap_len=6,
                    line_type=cv2.LINE_AA,
                )
            else:
                cv2.line(canvas, p1, p2, _col, _th, lineType=cv2.LINE_AA)

        _blend_roi(
            image,
            min(ax, bx) - pad,
            min(ay, by) - pad,
            max(ax, bx) + pad,
            max(ay, by) + pad,
            edge_alpha,
            _paint_edge,
        )

    # Clean layer: joints (solid observed dots; hollow dots for bridged joints).
    for k_idx, point in enumerate(parsed_points):
        if point is None or not clean_visible[k_idx]:
            continue
        is_bridged = point[3] or point[4] == "inferred"
        pt_color = _dim_color(color) if is_bridged else color
        pt_alpha = joint_alpha[k_idx]
        cx, cy = point[0], point[1]
        radius = 3
        pad = radius + 4

        def _paint_joint(
            canvas: np.ndarray,
            ox: int,
            oy: int,
            *,
            _cx: int = cx,
            _cy: int = cy,
            _col: Tuple[int, int, int] = pt_color,
            _hollow: bool = is_bridged,
            _r: int = radius,
        ) -> None:
            cv2.circle(
                canvas,
                (_cx - ox, _cy - oy),
                _r,
                _col,
                thickness=1 if _hollow else -1,
                lineType=cv2.LINE_AA,
            )

        _blend_roi(
            image,
            cx - pad,
            cy - pad,
            cx + pad,
            cy + pad,
            pt_alpha,
            _paint_joint,
        )

    return state


def _draw_person(
    image,
    person: Dict[str, object],
    keypoint_conf_thresh: Optional[float] = None,
    draw_bbox: bool = True,
    *,
    visibility_mode: str = "clean",
    visibility_state: Optional[Dict[Tuple[int, int], bool]] = None,
) -> None:
    """Backward-compatible wrapper delegating to :func:`draw_person_pose`."""
    draw_person_pose(
        image,
        person,
        visibility_mode=visibility_mode,
        keypoint_conf_thresh=keypoint_conf_thresh,
        draw_bbox=draw_bbox,
        visibility_state=visibility_state,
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
        has_track_interp = "interpolated" in tracks_df.columns
        for _, t_row in t_rows.iterrows():
            tid = int(t_row["track_id"])
            person_pose = p_rows[p_rows["track_id"] == tid]
            has_interp = "interpolated" in person_pose.columns
            has_vis_score = "visibility_score" in person_pose.columns
            has_vis_state = "vis_state" in person_pose.columns
            keypoints_3d: List[Optional[List[object]]] = [None] * 17
            visibility_scores: Optional[List[Optional[float]]] = (
                [None] * 17 if has_vis_score else None
            )
            vis_states: Optional[List[Optional[str]]] = (
                [None] * 17 if has_vis_state else None
            )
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
                    pad_n = kp_idx - len(keypoints_3d) + 1
                    keypoints_3d.extend([None] * pad_n)
                    if visibility_scores is not None:
                        visibility_scores.extend([None] * pad_n)
                    if vis_states is not None:
                        vis_states.extend([None] * pad_n)
                keypoints_3d[kp_idx] = [
                    x_val,
                    y_val,
                    z_val,
                    conf_val,
                    bool(r.interpolated) if has_interp else False,
                ]
                if visibility_scores is not None:
                    v_val = float(r.visibility_score)
                    visibility_scores[kp_idx] = v_val if math.isfinite(v_val) else 0.0
                if vis_states is not None:
                    raw_vs = r.vis_state
                    vis_states[kp_idx] = str(raw_vs) if pd.notna(raw_vs) else None
            track_interp = (
                bool(t_row["interpolated"])
                if has_track_interp and pd.notna(t_row["interpolated"])
                else False
            )
            person_entry: Dict[str, object] = {
                "track_id": tid,
                "track_label": str(t_row["track_label"]),
                "bbox_xyxy": [
                    float(t_row["bbox_x1"]),
                    float(t_row["bbox_y1"]),
                    float(t_row["bbox_x2"]),
                    float(t_row["bbox_y2"]),
                ],
                "confidence": float(t_row["track_confidence"]),
                "interpolated": track_interp,
                "keypoints_3d": keypoints_3d,
            }
            if visibility_scores is not None:
                person_entry["visibility_scores"] = visibility_scores
            if vis_states is not None:
                person_entry["vis_states"] = vis_states
            persons.append(person_entry)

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
    vis_state: Dict[Tuple[int, int], bool] = {}
    try:
        for frame_entry in frames:
            image_name = frame_entry.get("image_name")
            frame_path = frames_dir / str(image_name)
            image = cv2.imread(str(frame_path))
            if image is None:
                skipped += 1
                continue

            frame_persons = frame_entry.get("persons", [])
            active_tids = {int(p.get("track_id", -1)) for p in frame_persons}
            for stale_key in [k for k in vis_state if k[0] not in active_tids]:
                del vis_state[stale_key]

            for person in frame_persons:
                draw_person_pose(
                    image=image,
                    person=person,
                    visibility_mode=config.visibility_mode,
                    keypoint_conf_thresh=config.keypoint_conf_thresh,
                    draw_bbox=config.draw_bbox,
                    visibility_state=vis_state,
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
    parser.add_argument(
        "--keypoint-conf-thresh",
        default=None,
        type=float,
        help=(
            "Optional flat confidence threshold overriding per-region visibility "
            "gating (pass 0.0 to draw all keypoints including zero-confidence ones)."
        ),
    )
    parser.add_argument(
        "--visibility-mode",
        choices=("clean", "debug"),
        default="clean",
        help="Overlay visibility style: 'clean' hides occluded joints; 'debug' shows them faint dashed.",
    )
    parser.add_argument(
        "--show-occluded",
        action="store_true",
        default=False,
        help="Shortcut for --visibility-mode debug (render occluded joints as faint dashed rings/bones).",
    )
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
    visibility_mode = "debug" if args.show_occluded else args.visibility_mode
    cfg = VisualizationConfig(
        camera_dir=args.camera_dir,
        output_video=args.output_video,
        input_json=args.input_json,
        frames_dir=args.frames_dir,
        output_fps=args.output_fps,
        keypoint_conf_thresh=args.keypoint_conf_thresh,
        visibility_mode=visibility_mode,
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

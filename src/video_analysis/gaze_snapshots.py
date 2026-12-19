"""Generate gaze overlay snapshot grids per interaction block.

For each block, samples frames at regular intervals and draws:
- Head bboxes for parent (orange) and child (blue)
- Gaze target points (circles) where each person is looking
- Gaze vector lines from head center to gaze target
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

from gaze_analysis.config import SessionBlock, frame_image_size, load_session_config
from gaze_analysis.gaze_categories import INOUT_THRESHOLD
from gaze_analysis.gazelle_runner import (
    _find_frame_paths,
    _find_frame_paths_by_timestamp,
)
from video_analysis.visualize_pose_tracks import (
    DEBUG_OCCLUDED_ALPHA,
    _draw_dashed_line,
    _draw_dashed_rectangle,
    _draw_label_pill,
)

# Track colors: parent = orange, child = blue
TRACK_COLORS = {
    0: (0, 140, 255),  # orange (BGR)
    1: (255, 140, 0),  # blue (BGR)
}
TRACK_LABELS = {0: "Parent", 1: "Child"}

# Colorblind-safe block colors (match pose_metrics / gaze_metrics)
BLOCK_COLORS = {
    "grocery": "#2196F3",
    "synchrony": "#4CAF50",
    "storybook": "#FF9800",
}
_PART_SUFFIX = re.compile(r"_part\d+$")


def _block_color(block: SessionBlock) -> str:
    """Resolve a block's color, honoring block.color and *_partN prefixes."""
    if block.color and block.color not in ("gray", "#999", "#999999"):
        return block.color
    base = _PART_SUFFIX.sub("", str(block.name))
    return BLOCK_COLORS.get(block.name, BLOCK_COLORS.get(base, block.color or "#999"))


def _draw_dashed_arrow(
    image: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    *,
    thickness: int = 1,
    tip_length: float = 0.05,
    alpha: float = DEBUG_OCCLUDED_ALPHA,
) -> None:
    """Draw a faint anti-aliased dashed arrow + hollow target ring."""
    overlay = image.copy()
    _draw_dashed_line(
        overlay,
        pt1,
        pt2,
        color,
        thickness=thickness,
        dash_len=7,
        gap_len=5,
        line_type=cv2.LINE_AA,
    )
    dx = float(pt2[0] - pt1[0])
    dy = float(pt2[1] - pt1[1])
    dist = math.hypot(dx, dy)
    if dist >= 1.0:
        tip = max(6.0, dist * float(tip_length))
        angle = math.atan2(dy, dx)
        for sign in (-1.0, 1.0):
            wing = angle + math.pi + sign * (math.pi / 6.0)
            wx = int(round(pt2[0] + tip * math.cos(wing)))
            wy = int(round(pt2[1] + tip * math.sin(wing)))
            cv2.line(overlay, pt2, (wx, wy), color, thickness, lineType=cv2.LINE_AA)
    cv2.circle(overlay, pt2, 8, color, 1, lineType=cv2.LINE_AA)
    a = float(np.clip(alpha, 0.0, 1.0))
    cv2.addWeighted(overlay, a, image, 1.0 - a, 0.0, dst=image)


def draw_gaze_overlay(
    image: np.ndarray,
    gaze_rows: pd.DataFrame,
    head_rows: pd.DataFrame,
    image_width: int,
    image_height: int,
    parent_id: int = 0,
    child_id: int = 1,
    *,
    show_occluded: bool = False,
) -> np.ndarray:
    """Draw gaze vectors and head bboxes on a single frame.

    Solid gaze arrows and target bulls-eyes are only rendered when
    ``inout_score >= INOUT_THRESHOLD`` (0.5). When ``inout_score < 0.5``,
    the solid arrow is omitted and replaced with a muted
    ``"out of view (io=0.xx)"`` pill (plus a faint dashed arrow when
    ``show_occluded=True``). Head boxes derived from ``body_bbox_fallback``
    are drawn dashed.

    Args:
        image: BGR image array.
        gaze_rows: Gaze rows for this frame (track_id, gaze_peak_x/y, inout_score).
        head_rows: Head bbox rows for this frame (track_id, head_x1/y1/x2/y2,
            optional head_source).
        image_width: Frame width.
        image_height: Frame height.
        parent_id: Parent track ID.
        child_id: Child track ID.
        show_occluded: Draw faint dashed gaze arrow when ``inout_score < 0.5``.

    Returns:
        Annotated image.
    """
    img = image.copy()
    h, w = img.shape[:2]
    role_colors = {
        parent_id: TRACK_COLORS[0],
        child_id: TRACK_COLORS[1],
    }
    role_labels = {
        parent_id: "Parent",
        child_id: "Child",
    }

    for _, hrow in head_rows.iterrows():
        tid = int(hrow["track_id"])
        color = role_colors.get(tid, (200, 200, 200))
        label = role_labels.get(tid, f"T{tid}")

        hx1 = float(hrow["head_x1"])
        hy1 = float(hrow["head_y1"])
        hx2 = float(hrow["head_x2"])
        hy2 = float(hrow["head_y2"])
        if not (
            math.isfinite(hx1)
            and math.isfinite(hy1)
            and math.isfinite(hx2)
            and math.isfinite(hy2)
        ):
            continue

        # Head bbox (normalized -> pixel); dashed when body_bbox_fallback.
        x1 = int(hx1 * w)
        y1 = int(hy1 * h)
        x2 = int(hx2 * w)
        y2 = int(hy2 * h)
        head_source = (
            str(hrow["head_source"])
            if "head_source" in hrow.index and pd.notna(hrow["head_source"])
            else ""
        )
        if head_source == "body_bbox_fallback":
            _draw_dashed_rectangle(
                img, (x1, y1), (x2, y2), color, thickness=2, line_type=cv2.LINE_AA
            )
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        # Label
        cv2.putText(
            img,
            label,
            (x1, max(12, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

        # Head center
        hcx = (x1 + x2) // 2
        hcy = (y1 + y2) // 2

        # Find matching gaze row
        gaze_match = gaze_rows[gaze_rows["track_id"] == tid]
        if gaze_match.empty:
            continue
        grow = gaze_match.iloc[0]

        inout = float(grow.get("inout_score", 1.0))
        in_view = math.isfinite(inout) and inout >= INOUT_THRESHOLD

        gpx = float(grow["gaze_peak_x"])
        gpy = float(grow["gaze_peak_y"])
        has_gaze_pt = math.isfinite(gpx) and math.isfinite(gpy)

        if in_view:
            if not has_gaze_pt:
                continue
            gx = int(gpx * w)
            gy = int(gpy * h)

            # Draw solid anti-aliased gaze vector line + target bulls-eye
            cv2.arrowedLine(
                img,
                (hcx, hcy),
                (gx, gy),
                color,
                2,
                line_type=cv2.LINE_AA,
                tipLength=0.05,
            )
            cv2.circle(img, (gx, gy), 8, color, 2, lineType=cv2.LINE_AA)
            cv2.circle(img, (gx, gy), 3, color, -1, lineType=cv2.LINE_AA)

            cv2.putText(
                img,
                f"io={inout:.2f}",
                (x2 + 3, y1 + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )
        else:
            if show_occluded and has_gaze_pt:
                gx = int(gpx * w)
                gy = int(gpy * h)
                _draw_dashed_arrow(img, (hcx, hcy), (gx, gy), color)
            pill_text = (
                f"out of view (io={inout:.2f})"
                if math.isfinite(inout)
                else "out of view (io=n/a)"
            )
            _draw_label_pill(
                img,
                pill_text,
                (x2 + 4, y1 + 14),
                (195, 195, 195),
                font_scale=0.38,
                thickness=1,
                bg_color=(28, 28, 28),
                bg_alpha=0.72,
                pad_x=4,
                pad_y=2,
            )

    return img


def generate_block_snapshots(
    camera_dir: Path,
    gaze_df: pd.DataFrame,
    head_bboxes_df: pd.DataFrame,
    blocks: List[SessionBlock],
    output_dir: Path,
    n_samples: int = 8,
    image_width: int = 854,
    image_height: int = 480,
    parent_id: int = 0,
    child_id: int = 1,
    frame_rate: float = 5.0,
    *,
    show_occluded: bool = False,
) -> List[Path]:
    """Generate gaze overlay snapshot grids for each block.

    Args:
        camera_dir: Camera directory with frames/ subdirectory.
        gaze_df: Gaze CSV DataFrame.
        head_bboxes_df: Head bbox DataFrame.
        blocks: Session block definitions.
        output_dir: Directory to save snapshot images.
        n_samples: Number of frames to sample per block.
        image_width: Frame width.
        image_height: Frame height.
        parent_id: Parent track ID.
        child_id: Child track ID.
        frame_rate: Extraction rate (links time-grid frame_idx to images).

    Returns:
        List of saved file paths.
    """
    frame_paths: Dict[int, Path] = dict(_find_frame_paths(camera_dir, frame_rate))
    ts_frame_paths = _find_frame_paths_by_timestamp(camera_dir)
    if ts_frame_paths and not gaze_df.empty:
        for fidx, ts in (
            gaze_df[["frame_idx", "timestamp_s"]]
            .drop_duplicates("frame_idx")
            .itertuples(index=False)
        ):
            fidx_int = int(fidx)
            if fidx_int not in frame_paths:
                matched = ts_frame_paths.get(round(float(ts), 6))
                if matched is not None:
                    frame_paths[fidx_int] = matched

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    for block in blocks:
        # Filter gaze to block
        block_gaze = gaze_df[
            (gaze_df["timestamp_s"] >= block.start_s)
            & (gaze_df["timestamp_s"] <= block.end_s)
        ]
        if block_gaze.empty:
            print(f"[gaze-snapshots] no gaze data for block '{block.name}', skipping")
            continue

        # Get unique frames with gaze data
        available_frames = sorted(
            set(block_gaze["frame_idx"].unique()) & set(frame_paths.keys())
        )
        if not available_frames:
            continue

        # Sample evenly
        n = min(n_samples, len(available_frames))
        indices = np.linspace(0, len(available_frames) - 1, n, dtype=int)
        sampled_frames = [available_frames[i] for i in indices]

        # Generate annotated frames (keep (fidx, img) paired so unreadable frames
        # never shift filenames onto subsequent frames).
        rendered_frames: List[Tuple[int, np.ndarray]] = []
        for fidx in sampled_frames:
            img = cv2.imread(str(frame_paths[fidx]))
            if img is None:
                continue

            frame_gaze = block_gaze[block_gaze["frame_idx"] == fidx]
            frame_heads = head_bboxes_df[head_bboxes_df["frame_idx"] == fidx]

            annotated = draw_gaze_overlay(
                img,
                frame_gaze,
                frame_heads,
                image_width,
                image_height,
                parent_id,
                child_id,
                show_occluded=show_occluded,
            )

            # Add timestamp label
            ts = frame_gaze["timestamp_s"].iloc[0] if not frame_gaze.empty else 0
            minutes = int(ts // 60)
            seconds = ts % 60
            label = f"{block.name} | {minutes:02d}:{seconds:04.1f} (f{fidx})"
            cv2.putText(
                annotated,
                label,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                label,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

            rendered_frames.append((int(fidx), annotated))

        if not rendered_frames:
            continue

        # Create contact sheet grid
        grid = _make_contact_sheet([img for _, img in rendered_frames], n_cols=4)

        # Save individual frames
        for i, (fidx, img) in enumerate(rendered_frames):
            ts = float(
                block_gaze[block_gaze["frame_idx"] == fidx]["timestamp_s"].iloc[0]
            )
            total_secs = int(round(ts))
            minutes, secs = divmod(total_secs, 60)
            fname = f"gaze_{block.name}_{i:02d}_{minutes}m{secs:02d}s_f{fidx}.jpg"
            path = output_dir / fname
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Save contact sheet
        grid_path = output_dir / f"gaze_grid_{block.name}.jpg"
        cv2.imwrite(str(grid_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved_paths.append(grid_path)
        print(
            f"[gaze-snapshots] saved {len(rendered_frames)} frames + grid for block "
            f"'{block.name}' to {output_dir}"
        )

    return saved_paths


def _make_contact_sheet(
    images: List[np.ndarray],
    n_cols: int = 4,
    padding: int = 4,
) -> np.ndarray:
    """Arrange images in a grid contact sheet.

    Args:
        images: List of BGR images (all same size).
        n_cols: Number of columns.
        padding: Pixel padding between images.

    Returns:
        Contact sheet image.
    """
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)

    h, w = images[0].shape[:2]
    n_rows = (len(images) + n_cols - 1) // n_cols

    sheet_h = n_rows * h + (n_rows - 1) * padding
    sheet_w = n_cols * w + (n_cols - 1) * padding
    sheet = np.zeros((sheet_h, sheet_w, 3), dtype=np.uint8)

    for idx, img in enumerate(images):
        r = idx // n_cols
        c = idx % n_cols
        y = r * (h + padding)
        x = c * (w + padding)
        # Resize if needed
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        sheet[y : y + h, x : x + w] = img

    return sheet


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="video-gaze-snapshots",
        description="Generate gaze overlay snapshot grids per block.",
    )
    parser.add_argument("--camera-dir", required=True, type=str)
    parser.add_argument("--session-config", required=True, type=str)
    parser.add_argument("--camera-id", default="camera_a", type=str)
    parser.add_argument("--gaze-csv", default="gaze_heatmap.csv", type=str)
    parser.add_argument("--pose-input", default="pose_3d_smooth.csv", type=str)
    parser.add_argument("--tracks-input", default="tracks_2d_smooth.csv", type=str)
    parser.add_argument("--n-samples", default=8, type=int)
    parser.add_argument("--output-dir", default="block_checks", type=str)
    parser.add_argument(
        "--show-occluded",
        action="store_true",
        default=False,
        help="Draw faint dashed gaze arrows even when inout_score < 0.5.",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()

    camera_dir = Path(args.camera_dir)
    config = load_session_config(args.session_config)
    mapping = config.get_camera_mapping(args.camera_id)
    blocks = config.blocks_for_camera(args.camera_id)

    gaze_df = pd.read_csv(camera_dir / args.gaze_csv)
    pose_df = pd.read_csv(camera_dir / args.pose_input)
    tracks_df = pd.read_csv(camera_dir / args.tracks_input)

    from gaze_analysis.head_bbox import extract_head_bboxes

    image_width, image_height = frame_image_size(
        camera_dir, (config.image_width, config.image_height)
    )
    head_bboxes_df = extract_head_bboxes(pose_df, tracks_df, image_width, image_height)

    output_dir = camera_dir / args.output_dir
    generate_block_snapshots(
        camera_dir,
        gaze_df,
        head_bboxes_df,
        blocks,
        output_dir,
        n_samples=args.n_samples,
        image_width=image_width,
        image_height=image_height,
        parent_id=mapping.parent_track_id,
        child_id=mapping.child_track_id,
        frame_rate=config.frame_rate,
        show_occluded=args.show_occluded,
    )


if __name__ == "__main__":
    main()

"""Generate gaze overlay snapshot grids per interaction block."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd

from gaze_analysis.config import SessionBlock, frame_image_size, load_session_config
from gaze_analysis.gazelle_runner import _find_frame_paths
from video_analysis._common import build_cli_parser, slice_time

TRACK_COLORS = {0: (0, 140, 255), 1: (255, 140, 0)}
TRACK_LABELS = {0: "Parent", 1: "Child"}


def draw_gaze_overlay(
    image: np.ndarray,
    gaze_rows: pd.DataFrame,
    head_rows: pd.DataFrame,
    image_width: int,
    image_height: int,
    parent_id: int = 0,
    child_id: int = 1,
) -> np.ndarray:
    """Draw gaze vectors and head bboxes on a single frame."""
    del image_width, image_height
    img = image.copy()
    h, w = img.shape[:2]
    styles = {
        parent_id: ("Parent", TRACK_COLORS[0]),
        child_id: ("Child", TRACK_COLORS[1]),
    }
    font = cv2.FONT_HERSHEY_SIMPLEX

    for _, hrow in head_rows.iterrows():
        tid = int(hrow["track_id"])
        label, color = styles.get(tid, (f"T{tid}", (200, 200, 200)))
        c = [float(hrow[k]) for k in ("head_x1", "head_y1", "head_x2", "head_y2")]
        if not all(math.isfinite(v) for v in c):
            continue
        x1, y1, x2, y2 = int(c[0] * w), int(c[1] * h), int(c[2] * w), int(c[3] * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, max(16, y1 - 5)), font, 0.5, color, 1)

        gm = gaze_rows[gaze_rows["track_id"] == tid]
        if gm.empty:
            continue
        grow = gm.iloc[0]
        gpx, gpy = float(grow["gaze_peak_x"]), float(grow["gaze_peak_y"])
        if not (math.isfinite(gpx) and math.isfinite(gpy)):
            continue
        gx, gy = int(gpx * w), int(gpy * h)
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.arrowedLine(img, center, (gx, gy), color, 2, tipLength=0.05)
        cv2.circle(img, (gx, gy), 8, color, 2)
        cv2.circle(img, (gx, gy), 3, color, -1)
        inout = float(grow.get("inout_score", 1.0))
        if math.isfinite(inout):
            cv2.putText(img, f"io={inout:.2f}", (x2 + 3, y1 + 12), font, 0.35, color, 1)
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
    frame_rate: float = 6.0,
) -> List[Path]:
    """Generate gaze overlay snapshot grids for each block."""
    frame_paths = _find_frame_paths(camera_dir, frame_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []
    font = cv2.FONT_HERSHEY_SIMPLEX

    for blk in blocks:
        bg = slice_time(gaze_df, blk.start_s, blk.end_s)
        avail = (
            sorted(set(bg["frame_idx"].unique()) & set(frame_paths))
            if not bg.empty
            else []
        )
        if not avail:
            continue
        idx = np.linspace(0, len(avail) - 1, min(n_samples, len(avail)), dtype=int)
        pairs: List[Tuple[int, float, np.ndarray]] = []
        for fidx in (avail[i] for i in idx):
            img = cv2.imread(str(frame_paths[fidx]))
            if img is None:
                continue
            fg = bg[bg["frame_idx"] == fidx]
            fh = head_bboxes_df[head_bboxes_df["frame_idx"] == fidx]
            ann = draw_gaze_overlay(
                img, fg, fh, image_width, image_height, parent_id, child_id
            )
            ts = float(fg["timestamp_s"].iloc[0]) if not fg.empty else 0.0
            lbl = f"{blk.name} | {int(ts // 60):02d}:{ts % 60:04.1f} (f{fidx})"
            cv2.putText(ann, lbl, (10, 25), font, 0.6, (255, 255, 255), 2)
            cv2.putText(ann, lbl, (10, 25), font, 0.6, (0, 0, 0), 1)
            pairs.append((int(fidx), ts, ann))
        if not pairs:
            continue
        q90, q95 = [cv2.IMWRITE_JPEG_QUALITY, 90], [cv2.IMWRITE_JPEG_QUALITY, 95]
        for i, (fidx, ts, img) in enumerate(pairs):
            m, s = divmod(int(round(ts)), 60)
            cv2.imwrite(
                str(output_dir / f"gaze_{blk.name}_{i:02d}_{m}m{s:02d}s_f{fidx}.jpg"),
                img,
                q90,
            )
        grid = _make_contact_sheet([im for _, _, im in pairs], n_cols=4)
        grid_path = output_dir / f"gaze_grid_{blk.name}.jpg"
        cv2.imwrite(str(grid_path), grid, q95)
        saved_paths.append(grid_path)
    return saved_paths


def _make_contact_sheet(
    images: List[np.ndarray], n_cols: int = 4, padding: int = 4
) -> np.ndarray:
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    h, w = images[0].shape[:2]
    n_rows = (len(images) + n_cols - 1) // n_cols
    sh, sw = n_rows * h + (n_rows - 1) * padding, n_cols * w + (n_cols - 1) * padding
    sheet = np.zeros((sh, sw, 3), dtype=np.uint8)
    for idx, img in enumerate(images):
        y, x = (idx // n_cols) * (h + padding), (idx % n_cols) * (w + padding)
        sheet[y : y + h, x : x + w] = (
            img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h))
        )
    return sheet


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    specs = [
        ("--camera-dir", str),
        ("--session-config", str),
        ("--camera-id", "camera_a", str),
        ("--gaze-csv", "gaze_heatmap.csv", str),
        ("--pose-input", "pose_3d_smooth.csv", str),
        ("--tracks-input", "tracks_2d_smooth.csv", str),
        ("--n-samples", 8, int),
        ("--output-dir", "block_checks", str),
    ]
    return build_cli_parser(
        "video-gaze-snapshots", "Generate gaze overlay snapshot grids.", specs
    )


def main() -> None:
    """CLI entry point."""
    from gaze_analysis.head_bbox import extract_head_bboxes

    a = build_arg_parser().parse_args()
    cdir = Path(a.camera_dir)
    cfg = load_session_config(a.session_config)
    mp, blocks = cfg.get_camera_mapping(a.camera_id), cfg.blocks_for_camera(a.camera_id)
    w, h = frame_image_size(cdir, (cfg.image_width, cfg.image_height))
    pose_df, tracks_df = pd.read_csv(cdir / a.pose_input), pd.read_csv(
        cdir / a.tracks_input
    )
    heads = extract_head_bboxes(pose_df, tracks_df, w, h)
    generate_block_snapshots(
        cdir,
        pd.read_csv(cdir / a.gaze_csv),
        heads,
        blocks,
        cdir / a.output_dir,
        a.n_samples,
        w,
        h,
        mp.parent_track_id,
        mp.child_track_id,
        cfg.frame_rate,
    )


if __name__ == "__main__":
    main()

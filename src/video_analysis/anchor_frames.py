"""Pick representative frames for human parent/child labeling and render them."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from video_analysis._common import bbox_iou as _bbox_iou
from video_analysis._common import (
    build_cli_parser,
    read_frame_index,
    slice_time,
    write_json,
)

_BBOX_COLORS_BGR = ((0, 255, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0))
MIN_ANCHORS_PER_BLOCK = 2


@dataclass
class AnchorCandidate:
    """A frame proposed for annotation, with the tracked detections in it."""

    frame_idx: int
    timestamp_s: float
    tracks: List[dict] = field(default_factory=list)


@dataclass
class AnchorMetadata:
    """Per-anchor metadata written to ``manifest.json``."""

    anchor_idx: int
    frame_idx: int
    timestamp_s: float
    image_filename: str
    tracks: List[dict]


def _frame_is_clear(frame_rows: pd.DataFrame, max_iou: float) -> bool:
    if len(frame_rows) != 2:
        return False
    if "track_id" in frame_rows.columns and frame_rows["track_id"].nunique() != 2:
        return False
    boxes = frame_rows[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(float)
    return _bbox_iou(boxes[0], boxes[1]) <= max_iou


def _two_person_frames(
    tracks_df: pd.DataFrame, t_min: float, t_max: float
) -> List[Tuple[int, float, float, List[dict]]]:
    out: List[Tuple[int, float, float, List[dict]]] = []
    for fidx, grp in slice_time(tracks_df, t_min, t_max).groupby(
        "frame_idx", sort=True
    ):
        if len(grp) != 2:
            continue
        tids = grp["track_id"].to_numpy(dtype=int)
        if tids[0] == tids[1]:
            continue
        boxes = grp[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(float)
        tracks = [
            {"track_id": int(tids[i]), "bbox_xyxy": boxes[i].tolist()} for i in range(2)
        ]
        ts = float(grp["timestamp_s"].iloc[0])
        out.append((int(fidx), ts, _bbox_iou(boxes[0], boxes[1]), tracks))
    return out


def _spread(items: list, k: int) -> list:
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, k)).astype(int))
    return [items[int(i)] for i in idx]


def select_anchor_frames(
    tracks_df: pd.DataFrame,
    n_anchors: int = 10,
    max_iou: float = 0.3,
    edge_margin_s: float = 1.0,
    blocks: Sequence[Tuple[str, float, float]] | None = None,
    min_per_block: int = MIN_ANCHORS_PER_BLOCK,
) -> List[AnchorCandidate]:
    """Pick up to N evenly spread frames suitable for human annotation."""
    if tracks_df.empty or n_anchors < 1:
        return []
    t_min = float(tracks_df["timestamp_s"].min()) + edge_margin_s
    t_max = float(tracks_df["timestamp_s"].max()) - edge_margin_s
    if t_max <= t_min:
        return []
    frames = _two_person_frames(tracks_df, t_min, t_max)
    chosen: Dict[int, Tuple[int, float, float, List[dict]]] = {}
    for _name, start, end in blocks or []:
        in_blk = [f for f in frames if start <= f[1] <= end]
        picks = _spread([f for f in in_blk if f[2] <= max_iou], min_per_block)
        if len(picks) < min_per_block:
            taken = {f[0] for f in picks}
            fb = sorted((f for f in in_blk if f[0] not in taken), key=lambda f: f[2])
            picks += fb[: min_per_block - len(picks)]
        chosen.update({f[0]: f for f in picks})
    if len(chosen) < n_anchors:
        pool = [f for f in frames if f[2] <= max_iou and f[0] not in chosen]
        chosen.update({f[0]: f for f in _spread(pool, n_anchors - len(chosen))})
    cands = [AnchorCandidate(f[0], f[1], f[3]) for f in chosen.values()]
    return sorted(cands, key=lambda c: c.timestamp_s)


def _extract_frame_at_time(
    source_video: Path, timestamp_s: float, output_path: Path, ffmpeg_bin: str
) -> None:
    cmd = [
        ffmpeg_bin,
        *"-hide_banner -loglevel error -y -ss".split(),
        f"{timestamp_s:.6f}",
        "-i",
        str(source_video),
        *"-frames:v 1 -q:v 2".split(),
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _find_extracted_frame(
    frames_dir: Path, lookup: Dict[int, Path], frame_idx: int
) -> Optional[Path]:
    cand = lookup.get(frame_idx)
    if cand is not None and cand.exists():
        return cand
    direct = frames_dir / f"frame_{frame_idx + 1:06d}.jpg"
    return direct if direct.exists() else None


def _draw_overlay(raw_image_path: Path, tracks: List[dict], output_path: Path) -> None:
    import cv2

    img = cv2.imread(str(raw_image_path))
    if img is None:
        raise RuntimeError(f"Could not read extracted frame: {raw_image_path}")
    for i, track in enumerate(tracks):
        x1, y1, x2, y2 = (int(round(float(v))) for v in track["bbox_xyxy"])
        color = _BBOX_COLORS_BGR[i % len(_BBOX_COLORS_BGR)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        ty = y1 - 10 if y1 >= 25 else y1 + 22
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            img,
            f"track {track['track_id']}",
            (x1, ty),
            font,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(output_path), img)


def extract_anchor_frames(
    tracks_csv: Path,
    source_video: Path,
    output_dir: Path,
    n_anchors: int = 10,
    max_iou: float = 0.3,
    edge_margin_s: float = 1.0,
    ffmpeg_bin: str = "ffmpeg",
    blocks: Sequence[Tuple[str, float, float]] | None = None,
) -> List[AnchorMetadata]:
    """Select anchor frames, render overlays (reading ``frames/`` when available), write manifest."""
    tracks_csv, output_dir = Path(tracks_csv), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(tracks_csv)
    cands = select_anchor_frames(df, n_anchors, max_iou, edge_margin_s, blocks)
    frames_dir = tracks_csv.parent / "frames"
    idx = read_frame_index(frames_dir) if frames_dir.is_dir() else None
    lookup = (
        {
            int(f): frames_dir / str(n)
            for f, n in zip(idx["frame_idx"], idx["image_name"])
        }
        if idx is not None and {"frame_idx", "image_name"} <= set(idx.columns)
        else {}
    )

    metadata: List[AnchorMetadata] = []
    for a_idx, cand in enumerate(cands, start=1):
        fname = f"anchor_{a_idx:02d}.jpg"
        out_path = output_dir / fname
        existing = _find_extracted_frame(frames_dir, lookup, cand.frame_idx)
        if existing is not None:
            _draw_overlay(existing, cand.tracks, out_path)
        else:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as h:
                tmp_path = Path(h.name)
            try:
                _extract_frame_at_time(
                    Path(source_video), cand.timestamp_s, tmp_path, ffmpeg_bin
                )
                _draw_overlay(tmp_path, cand.tracks, out_path)
            finally:
                tmp_path.unlink(missing_ok=True)
        colored = [
            {**t, "color_bgr": list(_BBOX_COLORS_BGR[i % len(_BBOX_COLORS_BGR)])}
            for i, t in enumerate(cand.tracks)
        ]
        metadata.append(
            AnchorMetadata(a_idx, cand.frame_idx, cand.timestamp_s, fname, colored)
        )

    write_json(output_dir / "manifest.json", [asdict(m) for m in metadata])
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for video-anchor-frames."""
    specs = [
        ("--tracks-csv", Path),
        ("--source-video", Path),
        ("--output-dir", Path),
        ("--n-anchors", 10, int),
        ("--max-iou", 0.3, float),
        ("--edge-margin-s", 1.0, float),
        ("--ffmpeg-bin", "ffmpeg", str),
    ]
    return build_cli_parser(
        "video-anchor-frames", "Pick and render anchor frames.", specs
    )


def main() -> None:
    """CLI entry point for video-anchor-frames."""
    metadata = extract_anchor_frames(**vars(build_arg_parser().parse_args()))
    print(json.dumps([asdict(m) for m in metadata], indent=2))


if __name__ == "__main__":
    main()

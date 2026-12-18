"""Gaze ground-truth labels collected in the portal (stored next to outputs)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gaze_analysis.config import SessionBlock
from portal.jobs import read_json, write_json

GAZE_LABELS_FILENAME = "gaze_labels.json"
GAZE_LABEL_FRAMES_PER_CAMERA = 30
PERSONS = ("parent", "child")

GAZE_TARGETS: dict[str, str] = {
    "partner_face": "The other person's face",
    "partner_body": "The other person's body or hands",
    "object": "An object (book, toy, food, ...)",
    "elsewhere": "Somewhere else",
    "cant_tell": "Can't tell",
}


def sample_gaze_label_frames(
    camera_dir: Path,
    blocks: Sequence[SessionBlock],
    frame_rate: float,
    n_frames: int = GAZE_LABEL_FRAMES_PER_CAMERA,
) -> list[dict[str, Any]]:
    """Deterministically sample frames with both people directly observed."""
    camera_dir = Path(camera_dir)
    index = pd.read_csv(camera_dir / "frames" / "frame_index.csv")
    images = dict(
        zip(
            np.rint(index["timestamp_s"].to_numpy(float) * frame_rate).astype(int),
            index["image_name"],
        )
    )
    tracks = pd.read_csv(camera_dir / "tracks_2d_smooth.csv")
    if "interpolated" in tracks.columns:
        tracks = tracks[~tracks["interpolated"].astype(bool)]
    tracks = tracks[tracks["track_label"].isin(PERSONS)]

    candidates: list[tuple[int, float, str, pd.DataFrame]] = []
    person_set = set(PERSONS)
    for frame_idx, group in tracks.groupby("frame_idx", sort=True):
        if set(group["track_label"]) != person_set or frame_idx not in images:
            continue
        t = float(group["timestamp_s"].iloc[0])
        block = next((b.name for b in blocks if b.start_s <= t <= b.end_s), None)
        if block is not None:
            candidates.append((int(frame_idx), t, block, group))
    if not candidates:
        return []

    picks = np.unique(
        np.linspace(0, len(candidates) - 1, min(n_frames, len(candidates)))
        .round()
        .astype(int)
    )
    items: list[dict[str, Any]] = []
    for i in picks:
        frame_idx, t, block, group = candidates[i]
        boxes = {
            row.track_label: [
                float(row.bbox_x1),
                float(row.bbox_y1),
                float(row.bbox_x2),
                float(row.bbox_y2),
            ]
            for row in group.itertuples()
        }
        items.append(
            {
                "frame_idx": frame_idx,
                "timestamp_s": round(t, 3),
                "block": block,
                "image_name": str(images[frame_idx]),
                "boxes": boxes,
            }
        )
    return items


def _validate(entry: dict[str, Any]) -> dict[str, Any]:
    if entry.get("person") not in PERSONS:
        raise ValueError(f"person must be one of {PERSONS}")
    if entry.get("target") not in GAZE_TARGETS:
        raise ValueError(f"target must be one of {list(GAZE_TARGETS)}")
    point = entry.get("point")
    if point is not None:
        if len(point) != 2 or not all(0.0 <= float(v) <= 1.0 for v in point):
            raise ValueError("point must be [x, y] in 0..1 image coordinates")
        point = [float(point[0]), float(point[1])]
    return {
        "frame_idx": int(entry["frame_idx"]),
        "timestamp_s": float(entry["timestamp_s"]),
        "person": entry["person"],
        "target": entry["target"],
        "point": point,
    }


def save_gaze_labels(
    camera_dir: Path, labels: Sequence[dict[str, Any]], labeler: str = ""
) -> Path:
    """Validate and atomically save gaze labels for one camera."""
    clean = [_validate(dict(entry)) for entry in labels]
    path = Path(camera_dir) / GAZE_LABELS_FILENAME
    write_json(
        path,
        {
            "labeler": labeler,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "targets": GAZE_TARGETS,
            "labels": clean,
        },
    )
    return path


def load_gaze_label_file(camera_dir: Path) -> dict[str, Any]:
    """Load the full gaze labels JSON dict for one camera (empty dict if none)."""
    data = read_json(Path(camera_dir) / GAZE_LABELS_FILENAME, default={})
    return data if isinstance(data, dict) else {}


def load_gaze_labels(camera_dir: Path) -> list[dict[str, Any]]:
    """Load saved gaze labels for one camera (empty list if none)."""
    labels = load_gaze_label_file(camera_dir).get("labels", [])
    return labels if isinstance(labels, list) else []

"""Session configuration and time-range helpers for gaze analysis."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class CameraPersonMapping:
    """Maps track IDs to parent/child roles for one camera."""

    camera_id: str
    parent_track_id: int
    child_track_id: int


@dataclass
class SessionBlock:
    """A labeled time window within the session."""

    name: str
    start_s: float
    end_s: float
    color: str = "gray"


@dataclass
class SessionConfig:
    """Top-level configuration for a gaze analysis session."""

    session_id: str
    output_dir: str
    image_width: int
    image_height: int
    frame_rate: float = 5.0
    camera_mappings: List[CameraPersonMapping] = field(default_factory=list)
    session_blocks: List[SessionBlock] = field(default_factory=list)
    session_blocks_by_camera: Dict[str, List[SessionBlock]] = field(
        default_factory=dict
    )

    def blocks_for_camera(self, camera_id: str) -> List[SessionBlock]:
        """Return analysis blocks on one camera's clock, falling back to shared."""
        return self.session_blocks_by_camera.get(camera_id, self.session_blocks)

    def get_session_block(
        self, name: str, camera_id: Optional[str] = None
    ) -> SessionBlock:
        """Return the named session block (scoped to ``camera_id`` if given)."""
        blocks = self.blocks_for_camera(camera_id) if camera_id else self.session_blocks
        for block in blocks:
            if block.name == name:
                return block
        raise KeyError(
            f"No session block named '{name}'. Available: {[b.name for b in blocks]}"
        )

    def get_camera_mapping(self, camera_id: str) -> CameraPersonMapping:
        """Return the parent/child track mapping for ``camera_id``."""
        for m in self.camera_mappings:
            if m.camera_id == camera_id:
                return m
        raise KeyError(f"No camera mapping found for '{camera_id}'")


def _validate_raw(data: Dict[str, Any]) -> None:
    if "session_id" not in data:
        raise ValueError("session_id is required")
    if not data.get("camera_mappings"):
        raise ValueError("camera_mappings is required and must be non-empty")
    for m in data["camera_mappings"]:
        if m.get("parent_track_id") == m.get("child_track_id"):
            raise ValueError(
                f"parent_track_id and child_track_id must differ (camera '{m.get('camera_id', '?')}')"
            )
    for k in ("image_width", "image_height", "frame_rate"):
        if k in data and data[k] <= 0:
            raise ValueError(f"{k} must be positive, got {data[k]}")
    all_blocks = list(data.get("session_blocks", []))
    for blks in (data.get("session_blocks_by_camera") or {}).values():
        all_blocks.extend(blks)
    for b in all_blocks:
        if b.get("start_s", 0) > b.get("end_s", 0):
            raise ValueError(
                f"Block '{b.get('name', '?')}': start_s ({b['start_s']}) must be <= end_s ({b['end_s']})"
            )


def load_session_config(path: Path | str) -> SessionConfig:
    """Load and validate a session config from a JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    _validate_raw(data)

    def _blks(raw: List[Dict[str, Any]]) -> List[SessionBlock]:
        return [
            SessionBlock(b["name"], b["start_s"], b["end_s"], b.get("color", "gray"))
            for b in raw
        ]

    return SessionConfig(
        session_id=data["session_id"],
        output_dir=data.get("output_dir", ""),
        image_width=data.get("image_width", 854),
        image_height=data.get("image_height", 480),
        frame_rate=data.get("frame_rate", 5.0),
        camera_mappings=[
            CameraPersonMapping(
                m["camera_id"], m["parent_track_id"], m["child_track_id"]
            )
            for m in data["camera_mappings"]
        ],
        session_blocks=_blks(data.get("session_blocks", [])),
        session_blocks_by_camera={
            c: _blks(blks)
            for c, blks in (data.get("session_blocks_by_camera") or {}).items()
        },
    )


def frame_image_size(
    camera_dir: Path | str, fallback: Tuple[int, int]
) -> Tuple[int, int]:
    """Return the (width, height) of a camera's extracted frames."""
    from PIL import Image

    first = next((Path(camera_dir) / "frames").glob("frame_*.jpg"), None)
    if first is None:
        return fallback
    with Image.open(first) as img:
        return img.size


def resolve_time_range(
    session_config: SessionConfig,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    time_block: Optional[str] = None,
    camera_id: Optional[str] = None,
) -> Tuple[float, float]:
    """Resolve CLI time-range arguments into a ``(start_s, end_s)`` pair."""
    if time_block is not None:
        b = session_config.get_session_block(time_block, camera_id=camera_id)
        return (b.start_s, b.end_s)
    return (
        start_s if start_s is not None else 0.0,
        end_s if end_s is not None else float("inf"),
    )


def filter_by_time_range(
    df: pd.DataFrame, start_s: float, end_s: float, time_column: str = "timestamp_s"
) -> pd.DataFrame:
    """Filter a DataFrame to rows within ``[start_s, end_s]``."""
    if start_s <= 0.0 and end_s == float("inf"):
        return df
    return df.loc[(df[time_column] >= start_s) & (df[time_column] <= end_s)].copy()


def filter_heatmaps_by_time_range(
    heatmaps: np.ndarray,
    keys: list[str],
    frame_to_timestamp: Dict[int, float],
    start_s: float,
    end_s: float,
) -> Tuple[np.ndarray, list[str]]:
    """Filter heatmaps array + keys to frames within ``[start_s, end_s]``."""
    if start_s <= 0.0 and end_s == float("inf"):
        return heatmaps, keys
    keep = [
        i
        for i, key in enumerate(keys)
        if (ts := frame_to_timestamp.get(int(key.split("_t")[0][1:]))) is not None
        and start_s <= ts <= end_s
    ]
    if not keep:
        tail = heatmaps.shape[1:] if heatmaps.ndim >= 2 else (64, 64)
        return np.empty((0, *tail), dtype=heatmaps.dtype), []
    return heatmaps[keep], [keys[i] for i in keep]


def add_time_range_args(parser: argparse.ArgumentParser) -> None:
    """Add shared --start-s, --end-s, --time-block arguments to a CLI parser."""
    g = parser.add_argument_group("time range")
    g.add_argument("--start-s", type=float, default=None, help="Start time in seconds.")
    g.add_argument("--end-s", type=float, default=None, help="End time in seconds.")
    g.add_argument(
        "--time-block", type=str, default=None, help="Named session block range."
    )

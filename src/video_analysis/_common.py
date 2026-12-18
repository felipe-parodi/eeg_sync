"""Shared constants, geometry, I/O, video encoding, and plotting helpers."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_EDGE_A = (0, 0, 1, 2, 5, 5, 7, 6, 8, 5, 6, 11, 11, 13, 12, 14)
_EDGE_B = (1, 2, 3, 4, 6, 7, 9, 8, 10, 11, 12, 12, 13, 15, 14, 16)
COCO17_EDGES: Tuple[Tuple[int, int], ...] = tuple(zip(_EDGE_A, _EDGE_B))
TRACK_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 128, 255),
    1: (255, 160, 0),
    2: (0, 220, 0),
    3: (180, 0, 255),
}
BLOCK_COLORS: Dict[str, str] = {
    "grocery": "#2196F3",
    "synchrony": "#4CAF50",
    "storybook": "#FF9800",
}
JOURNAL_STYLE: Dict[str, Any] = {
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
}
_PART_SUFFIX = re.compile(r"_part\d+$")
_REQUIRED = object()


def color_for_track(track_id: int) -> Tuple[int, int, int]:
    """Return BGR color for ``track_id``."""
    return TRACK_COLORS.get(track_id, (180, 180, 180))


def block_color(block: Any) -> str:
    """Resolve plot color for a block (stripping ``_partN`` suffixes)."""
    name = block if isinstance(block, str) else getattr(block, "name", "")
    base = _PART_SUFFIX.sub("", str(name))
    explicit = None if isinstance(block, str) else getattr(block, "color", None)
    return BLOCK_COLORS.get(name) or BLOCK_COLORS.get(base) or explicit or "#999"


def keypoint_name_to_index(name: str) -> int:
    """Map ``kp_NNN`` keypoint name to integer index 0..16."""
    if name.startswith("kp_"):
        return int(name[3:])
    raise ValueError(f"Unknown keypoint name: {name!r}")


def parse_time(time_str: str) -> float:
    """Parse ``MM:SS``, ``MM:SS.ff``, or ``HH:MM:SS`` to seconds."""
    parts = time_str.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"Cannot parse time: {time_str!r}")


def format_time_ms(seconds: float) -> str:
    """Format seconds as ``MM:SS.ff``."""
    m = int(seconds) // 60
    return f"{m:02d}:{seconds - m * 60:05.2f}"


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU between two ``(x1, y1, x2, y2)`` boxes."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0.0 else 0.0


def bbox_areas(df: pd.DataFrame) -> pd.Series:
    """Vectorized bbox area for a tracks DataFrame."""
    w = (df["bbox_x2"].astype(float) - df["bbox_x1"].astype(float)).clip(lower=0.0)
    h = (df["bbox_y2"].astype(float) - df["bbox_y1"].astype(float)).clip(lower=0.0)
    return w * h


def slice_time(
    df: pd.DataFrame, start_s: float, end_s: float, inclusive: bool = True
) -> pd.DataFrame:
    """Slice rows by ``timestamp_s`` in ``[start_s, end_s]`` or ``[start_s, end_s)``."""
    ts = df["timestamp_s"]
    return df[(ts >= start_s) & (ts <= end_s if inclusive else ts < end_s)]


def read_frame_index(frames_dir: Path) -> Optional[pd.DataFrame]:
    """Read ``frames/frame_index.csv`` if present and non-empty."""
    path = Path(frames_dir) / "frame_index.csv"
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    return None if df.empty else df


def read_achieved_fps(frames_dir: Path, default: float = 5.0) -> float:
    """Read achieved FPS from ``frames/extraction_info.json`` with fallback."""
    info_path = Path(frames_dir) / "extraction_info.json"
    if info_path.exists():
        try:
            payload = json.loads(info_path.read_text(encoding="utf-8"))
            for key in ("achieved_fps", "fps", "extracted_fps"):
                val = payload.get(key)
                if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                    return float(val)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return default


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy scalars and replace non-finite floats with None."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def write_json(path: Path, payload: Any) -> None:
    """Write strict RFC 8259 JSON (``allow_nan=False``) with non-finite floats as null."""
    text = json.dumps(sanitize_json(payload), indent=2, allow_nan=False)
    Path(path).write_text(text, encoding="utf-8")


def write_csv_or_empty(df: pd.DataFrame, path: Path, cols: Sequence[str]) -> None:
    """Write ``df`` to CSV, or header-only ``cols`` when empty."""
    (df if not df.empty else pd.DataFrame(columns=list(cols))).to_csv(path, index=False)


def save_figure(fig: Any, output_path: Path, tag: str) -> None:
    """Save figure as PNG + SVG and close it."""
    import matplotlib.pyplot as plt

    fig.savefig(f"{output_path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output_path}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[{tag}] saved {output_path}.png/.svg")


def plot_block_boxplot_and_timeseries(
    df: pd.DataFrame,
    blocks: Sequence[Any],
    value_col: str,
    ylabel: str,
    title: str,
    output_path: Path,
    tag: str,
    ylim: Optional[Tuple[float, float]] = None,
    rolling_s: float = 3.0,
) -> None:
    """Plot per-block boxplot (left) alongside per-block time series (right)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = set(df["block"].unique())
    shown = [b for b in blocks if b.name in present]
    if not shown:
        return
    names, colors = [b.name for b in shown], [block_color(b) for b in shown]
    y_top = None if ylim else max(float(df[value_col].quantile(0.99)) * 1.05, 1e-6)

    with plt.rc_context(JOURNAL_STYLE):
        n = len(shown)
        kw = {"width_ratios": [1.2] + [1] * n}
        fig, axes = plt.subplots(1, n + 1, figsize=(4 + 3.5 * n, 4), gridspec_kw=kw)
        data = [df.loc[df["block"] == nm, value_col].to_numpy() for nm in names]
        bp = axes[0].boxplot(data, tick_labels=names, patch_artist=True, widths=0.6)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        axes[0].set(ylabel=ylabel, title="Per-block comparison")
        if ylim is not None:
            axes[0].set_ylim(*ylim)

        for i, (blk, color) in enumerate(zip(shown, colors)):
            ax = axes[i + 1]
            sub = df[df["block"] == blk.name].sort_values("timestamp_s")
            t_rel = sub["timestamp_s"] - blk.start_s
            ax.plot(t_rel, sub[value_col], color=color, alpha=0.3, linewidth=0.5)
            if len(sub) > 10:
                diffs = np.diff(sub["timestamp_s"].to_numpy(dtype=float))
                pos = diffs[diffs > 1e-9]
                dt = float(np.median(pos)) if pos.size else 0.2
                win = max(1, min(int(round(rolling_s / dt)), len(sub) // 4))
                if win > 1:
                    roll = sub[value_col].rolling(win, center=True).mean()
                    ax.plot(t_rel, roll, color=color, linewidth=1.5)
            ax.set(ylim=ylim or (0, y_top), xlabel="Time in block (s)")
            ax.set_title(blk.name.capitalize())
            if i > 0:
                ax.set_yticklabels([])
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
        fig.tight_layout()
        save_figure(fig, output_path, tag)


class FrameVideoWriter:
    """Write BGR frames to browser-playable H.264 MP4 via ffmpeg, or cv2 mp4v."""

    def __init__(
        self,
        output_path: Path,
        fps: float,
        width: int,
        height: int,
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._cv_writer: Any = None
        ffmpeg = shutil.which(ffmpeg_bin)
        if ffmpeg:
            self.codec = "libx264"
            in_args = "-hide_banner -loglevel error -y -f rawvideo -vcodec rawvideo -pix_fmt bgr24".split()
            out_args = "-vf pad=ceil(iw/2)*2:ceil(ih/2)*2 -c:v libx264 -pix_fmt yuv420p -movflags +faststart -preset veryfast -crf 23".split()
            cmd = [
                ffmpeg,
                *in_args,
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps:.6f}",
                "-i",
                "-",
                *out_args,
                str(self.output_path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            return
        import cv2

        self.codec = "mp4v"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._cv_writer = cv2.VideoWriter(
            str(self.output_path), fourcc, fps, (width, height)
        )
        if not self._cv_writer.isOpened():
            raise RuntimeError(f"Failed to open video writer at: {self.output_path}")

    def write(self, frame: np.ndarray) -> None:
        """Write one BGR uint8 frame."""
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self._cv_writer.write(frame)

    def release(self) -> None:
        """Finalize and close the underlying encoder."""
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            err = (
                self._proc.stderr.read().decode("utf-8", "replace")
                if self._proc.stderr
                else ""
            )
            rc = self._proc.wait()
            self._proc = None
            if rc != 0:
                raise RuntimeError(
                    f"ffmpeg failed ({rc}) for {self.output_path}: {err.strip()}"
                )
        elif self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def validate_required_columns(
    df: pd.DataFrame, required: Iterable[str], name: str
) -> None:
    """Raise ValueError if any required column is missing from ``df``."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def build_cli_parser(
    prog: str, description: str, specs: Sequence[Tuple[Any, ...]]
) -> argparse.ArgumentParser:
    """Build ArgumentParser from compact tuples: ``(flag, type)`` or ``(flag, default, type_or_kw)``."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
    for spec in specs:
        if len(spec) == 2 and isinstance(spec[1], dict):
            parser.add_argument(spec[0], **spec[1])
        elif len(spec) == 2:
            parser.add_argument(spec[0], required=True, type=spec[1])
        else:
            flag, default, tp = spec
            parser.add_argument(flag, default=default, type=tp)
    return parser

"""Shared scaffolding for gaze inference runners (PaGE and Gaze-LLE)."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple, TypeVar

import numpy as np
import pandas as pd

from gaze_analysis.config import (
    SessionConfig,
    add_time_range_args,
    filter_by_time_range,
    frame_image_size,
    load_session_config,
    resolve_time_range,
)
from gaze_analysis.gaze_schema import GAZE_HEATMAP_COLUMNS
from gaze_analysis.head_bbox import extract_head_bboxes

_T = TypeVar("_T", bound="BaseGazeConfig")


@dataclass
class BaseGazeConfig:
    """Common configuration for single-camera gaze inference."""

    camera_dir: str
    session_config_path: str
    camera_id: str = "camera_a"
    device: str = "auto"
    model_name: str = ""
    batch_size: int = 16
    half: bool = True
    max_frames: int = 0
    gaze_fps: float = 0.0
    start_s: float | None = None
    end_s: float | None = None
    time_block: str | None = None
    pose_input: str = "pose_3d.csv"
    tracks_input: str = "tracks_2d.csv"
    output_dir: str | None = None
    output_csv: str = "gaze_heatmap.csv"
    output_npz: str = "gaze_heatmaps.npz"


def resolve_device(preference: str) -> str:
    """Resolve device preference to an actual device string."""
    from video_inference.device import resolve_device as _resolve

    return _resolve(preference)


def _read_frame_index(camera_dir: Path) -> pd.DataFrame | None:
    p = Path(camera_dir) / "frames" / "frame_index.csv"
    return pd.read_csv(p) if p.exists() else None


def find_frame_paths(camera_dir: Path, frame_rate: float) -> Dict[int, Path]:
    """Map time-grid ``frame_idx`` (``round(t * frame_rate)``) to image paths."""
    idx = _read_frame_index(camera_dir)
    if idx is None or idx.empty:
        return {}
    fdir = Path(camera_dir) / "frames"
    grid = np.rint(idx["timestamp_s"].to_numpy(float) * frame_rate).astype(int)
    return {int(g): fdir / n for g, n in zip(grid, idx["image_name"])}


def resolve_frame_paths(
    camera_dir: Path, head_df: pd.DataFrame, frame_rate: float
) -> Dict[int, Path]:
    """Match ``head_df`` frames via rounded ``timestamp_s``, grid, or raw index."""
    idx = _read_frame_index(camera_dir)
    if idx is None or idx.empty:
        raise FileNotFoundError(f"No frames/frame_index.csv under {camera_dir}")
    fdir = Path(camera_dir) / "frames"
    ts = idx["timestamp_s"].to_numpy(float)
    names = idx["image_name"].tolist()
    ts_m = {round(float(t), 6): fdir / n for t, n in zip(ts, names)}
    gr_m = {
        int(g): fdir / n for g, n in zip(np.rint(ts * frame_rate).astype(int), names)
    }
    rw_m = (
        {int(f): fdir / n for f, n in zip(idx["frame_idx"], names)}
        if "frame_idx" in idx
        else {}
    )
    if head_df.empty:
        return gr_m
    out: Dict[int, Path] = {}
    uniq = head_df.drop_duplicates("frame_idx")[["frame_idx", "timestamp_s"]]
    for r in uniq.itertuples(index=False):
        fi = int(r.frame_idx)
        p = ts_m.get(round(float(r.timestamp_s), 6)) or gr_m.get(fi) or rw_m.get(fi)
        if p is not None:
            out[fi] = p
    return out


def subsample_frame_indices(
    frame_indices: List[int], frame_rate: float, target_fps: float
) -> List[int]:
    """Keep every n-th time-grid frame so gaze runs at ``target_fps``."""
    if target_fps <= 0 or target_fps >= frame_rate:
        return list(frame_indices)
    step = max(1, int(round(frame_rate / target_fps)))
    return [f for f in frame_indices if f % step == 0]


def heatmap_peak(heatmap: np.ndarray) -> Tuple[float, float, float]:
    """Sub-pixel 3x3 peak ``(x, y, peak_value)`` of a 2D heatmap."""
    hm = np.asarray(heatmap, dtype=np.float32)
    h, w = hm.shape
    py, px = np.unravel_index(int(np.argmax(hm)), hm.shape)
    val = float(hm[py, px])
    y0, y1, x0, x1 = max(0, py - 1), min(h, py + 2), max(0, px - 1), min(w, px + 2)
    patch = hm[y0:y1, x0:x1]
    wts = np.clip(patch - float(patch.min()), 0.0, None)
    tot = float(wts.sum())
    if tot > 0.0 and np.isfinite(tot):
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sx, sy = float((wts * xx).sum() / tot), float((wts * yy).sum() / tot)
    else:
        sx, sy = float(px), float(py)
    return sx / max(1, w - 1), sy / max(1, h - 1), val


def collect_gaze_rows(
    meta: pd.DataFrame, hms: np.ndarray, inouts: np.ndarray | None
) -> Tuple[List[dict], List[np.ndarray], List[str]]:
    """Build CSV rows, heatmaps, and NPZ keys for one frame's predictions."""
    io = np.ones(len(meta), dtype=np.float32) if inouts is None else inouts
    rows, out_hms, keys = [], [], []
    for k, r in enumerate(meta.itertuples(index=False)):
        gx, gy, pk = heatmap_peak(hms[k])
        fi, tid = int(r.frame_idx), int(r.track_id)
        rows.append(
            {
                "frame_idx": fi,
                "timestamp_s": float(r.timestamp_s),
                "track_id": tid,
                "gaze_peak_x": gx,
                "gaze_peak_y": gy,
                "gaze_peak_value": pk,
                "inout_score": float(io[k]),
                "head_source": r.head_source,
            }
        )
        out_hms.append(hms[k])
        keys.append(f"f{fi:06d}_t{tid}")
    return rows, out_hms, keys


def prepare_gaze_inputs(
    config: BaseGazeConfig,
) -> Tuple[SessionConfig, Path, int, int, pd.DataFrame, Dict[int, Path]]:
    """Load config/CSVs, validate frame index, filter by time, extract head boxes."""
    cam_dir = Path(config.camera_dir)
    out_dir = Path(config.output_dir) if config.output_dir else cam_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_session_config(config.session_config_path)
    cfg.get_camera_mapping(config.camera_id)
    if not (cam_dir / "frames" / "frame_index.csv").exists():
        raise FileNotFoundError(f"No frames/frame_index.csv under {cam_dir}")

    t0, t1 = resolve_time_range(
        cfg, config.start_s, config.end_s, config.time_block, camera_id=config.camera_id
    )
    pose_df = filter_by_time_range(pd.read_csv(cam_dir / config.pose_input), t0, t1)
    tracks_df = filter_by_time_range(pd.read_csv(cam_dir / config.tracks_input), t0, t1)
    w, h = frame_image_size(cam_dir, (cfg.image_width, cfg.image_height))
    head_df = extract_head_bboxes(pose_df, tracks_df, w, h)
    fpaths = resolve_frame_paths(cam_dir, head_df, cfg.frame_rate)
    head_df = head_df[head_df["frame_idx"].isin(fpaths)].copy()
    if config.max_frames > 0 and not head_df.empty:
        keep = sorted(head_df["frame_idx"].unique())[: config.max_frames]
        head_df = head_df[head_df["frame_idx"].isin(keep)].copy()
    if config.gaze_fps > 0 and not head_df.empty:
        fids = sorted(head_df["frame_idx"].unique())
        keep = subsample_frame_indices(fids, cfg.frame_rate, config.gaze_fps)
        head_df = head_df[head_df["frame_idx"].isin(keep)].copy()
    return cfg, out_dir, w, h, head_df, fpaths


def run_batched_gaze(
    frame_indices: List[int],
    batch_size: int,
    prep_frame: Callable[[int], Any],
    infer_batch: Callable[
        [List[int], List[Any]], Tuple[List[dict], List[np.ndarray], List[str]]
    ],
    log_every: int = 20,
) -> Tuple[List[dict], List[np.ndarray], List[str], float]:
    """Run prefetched batched gaze inference with a context-managed worker pool."""
    batches = [
        frame_indices[i : i + batch_size]
        for i in range(0, len(frame_indices), batch_size)
    ]
    rows, heatmaps, keys = [], [], []
    if not batches:
        return rows, heatmaps, keys, 0.0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(prep_frame, f) for f in batches[0]]
        for n, batch in enumerate(batches):
            prepped = [f.result() for f in futs]
            if n + 1 < len(batches):
                futs = [pool.submit(prep_frame, f) for f in batches[n + 1]]
            br, bh, bk = infer_batch(batch, prepped)
            rows.extend(br)
            heatmaps.extend(bh)
            keys.extend(bk)
            if (n + 1) % log_every == 0 or n + 1 == len(batches):
                done = min((n + 1) * batch_size, len(frame_indices))
                print(f"  Processed {done}/{len(frame_indices)} frames", flush=True)
    return rows, heatmaps, keys, time.perf_counter() - t0


def write_gaze_outputs(
    out_dir: Path,
    config: BaseGazeConfig,
    rows: List[dict],
    heatmaps: List[np.ndarray],
    keys: List[str],
    summary_extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Write ``gaze_heatmap.csv``, float16 ``gaze_heatmaps.npz``, and summary JSON."""
    gaze_df = pd.DataFrame(rows, columns=GAZE_HEATMAP_COLUMNS)
    csv_path = out_dir / config.output_csv
    gaze_df.to_csv(csv_path, index=False)
    npz_mb = 0.0
    if heatmaps:
        npz_path = out_dir / config.output_npz
        hm_arr = np.stack(heatmaps).astype(np.float16)
        np.savez_compressed(npz_path, heatmaps=hm_arr, keys=np.array(keys))
        npz_mb = npz_path.stat().st_size / (1024 * 1024)
    summary = {
        **summary_extra,
        "total_gaze_rows": len(gaze_df),
        "heatmap_npz_size_mb": round(npz_mb, 1),
        "output_csv": str(csv_path),
    }
    (out_dir / "gaze_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(gaze_df)} gaze rows to {csv_path}")
    return summary


def add_common_gaze_args(
    parser: argparse.ArgumentParser,
    *,
    default_model: str,
    default_batch_size: int = 16,
    model_choices: Sequence[str] | None = None,
    half_flags: Sequence[str] = ("--no-half",),
) -> None:
    """Register CLI flags shared by PaGE and Gaze-LLE runners."""
    parser.add_argument("--camera-dir", required=True, type=str)
    parser.add_argument("--session-config", required=True, type=str)
    m_kw: Dict[str, Any] = {"default": default_model, "type": str}
    if model_choices is not None:
        m_kw["choices"] = list(model_choices)
    parser.add_argument("--model-name", **m_kw)
    for flag, default, typ in (
        ("--camera-id", "camera_a", str),
        ("--device", "auto", str),
        ("--batch-size", default_batch_size, int),
        ("--gaze-fps", 0.0, float),
        ("--max-frames", 0, int),
        ("--pose-input", "pose_3d.csv", str),
        ("--tracks-input", "tracks_2d.csv", str),
        ("--output-dir", None, str),
        ("--output-csv", "gaze_heatmap.csv", str),
        ("--output-npz", "gaze_heatmaps.npz", str),
    ):
        parser.add_argument(flag, default=default, type=typ)
    parser.add_argument(
        *half_flags, dest="no_half", action="store_true", help="Run in float32."
    )
    add_time_range_args(parser)


def config_from_args(cls: type[_T], args: argparse.Namespace) -> _T:
    """Construct a gaze runner config dataclass from parsed CLI args."""
    vals = vars(args)
    valid = {f.name for f in fields(cls)}
    kw = {k: v for k, v in vals.items() if k in valid}
    kw["session_config_path"] = vals["session_config"]
    kw["half"] = not vals["no_half"]
    return cls(**kw)

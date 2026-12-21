"""Run Gazelle gaze estimation on video frames with precomputed head bboxes."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from gaze_analysis.config import (
    add_time_range_args,
    filter_by_time_range,
    frame_image_size,
    load_session_config,
    resolve_time_range,
)
from gaze_analysis.gaze_categories import (
    load_gaze_heatmaps as load_gaze_heatmaps,
)
from gaze_analysis.gaze_categories import (
    save_gaze_heatmaps,
)
from gaze_analysis.gaze_schema import GAZE_HEATMAP_COLUMNS
from gaze_analysis.head_bbox import extract_head_bboxes


@dataclass
class GazelleConfig:
    """Configuration for Gazelle inference on one camera."""

    camera_dir: str
    session_config_path: str
    camera_id: str = "camera_a"
    device: str = "auto"
    model_name: str = "gazelle_dinov2_vitl14_inout"
    batch_size: int = 16
    max_frames: int = 0
    start_s: float | None = None
    end_s: float | None = None
    time_block: str | None = None
    pose_input: str = "pose_3d.csv"
    tracks_input: str = "tracks_2d.csv"
    output_csv: str = "gaze_heatmap.csv"
    output_npz: str = "gaze_heatmaps.npz"
    # Run gaze on this many frames per second (0 = every extracted frame).
    gaze_fps: float = 0.0
    # Half precision on GPU: about twice as fast with matching heatmaps.
    half: bool = True


def _load_gazelle_model(model_name: str, device: str) -> Tuple[Any, Any]:
    """Load a Gazelle model via torch.hub.

    Args:
        model_name: One of the gazelle model names from hubconf.py.
        device: Torch device string ("cpu", "cuda", "mps").

    Returns:
        (model, transform) tuple.
    """
    import torch

    model, transform = torch.hub.load(
        "fkryan/gazelle",
        model_name,
        pretrained=True,
        source="github",
    )
    model = model.to(device)
    model.eval()
    return model, transform


def _resolve_device(preference: str) -> str:
    """Resolve device preference to actual device string."""
    from video_inference.device import resolve_device

    return resolve_device(preference)


def _load_frame_image(frame_path: Path, transform: Any) -> Any:
    """Load a single frame and apply the Gazelle transform.

    Args:
        frame_path: Path to the JPEG frame.
        transform: Torchvision transform from Gazelle.

    Returns:
        Transformed image tensor.
    """
    from PIL import Image

    img = Image.open(frame_path).convert("RGB")
    return transform(img)


def _find_frame_paths(camera_dir: Path, frame_rate: float) -> Dict[int, Path]:
    """Map time-grid frame_idx to frame image paths.

    Smoothed tables number frames by source-video time
    (``frame_idx = round(timestamp_s * frame_rate)``), while extracted images
    are numbered from 1 within the analysis windows. ``frame_index.csv``
    records each image's source time, which links the two.

    Args:
        camera_dir: Camera output directory containing frames/ subdirectory.
        frame_rate: Extraction rate used to build the time grid.

    Returns:
        Dict mapping time-grid frame_idx (int) to Path.
    """
    frames_dir = camera_dir / "frames"
    index_path = frames_dir / "frame_index.csv"
    if not index_path.exists():
        return {}
    index = pd.read_csv(index_path)
    grid_idx = np.rint(index["timestamp_s"].to_numpy(float) * frame_rate).astype(int)
    return {
        int(idx): frames_dir / name for idx, name in zip(grid_idx, index["image_name"])
    }


def _find_frame_paths_by_timestamp(camera_dir: Path) -> Dict[float, Path]:
    """Map microsecond-rounded source timestamps to frame image paths."""
    frames_dir = camera_dir / "frames"
    index_path = frames_dir / "frame_index.csv"
    if not index_path.exists():
        return {}
    index = pd.read_csv(index_path)
    if index.empty or not {"timestamp_s", "image_name"} <= set(index.columns):
        return {}
    return {
        round(float(ts), 6): frames_dir / str(name)
        for ts, name in zip(index["timestamp_s"], index["image_name"])
    }


def _resolve_frame_paths(
    camera_dir: Path,
    frame_rate: float,
    frame_timestamps: Mapping[int, float | None] | pd.DataFrame | None = None,
    *,
    ts_tol_s: float = 0.02,
) -> Dict[int, Path]:
    """Resolve ``frame_idx -> image Path`` avoiding 0-based vs time-grid collisions.

    Matches ``timestamp_s`` against ``frame_index.csv`` (exact or within
    tolerance) FIRST, then checks direct ``frame_index.csv`` ``frame_idx``
    entries, and ONLY falls back to ``round(timestamp_s * frame_rate)`` grid
    keys when no timestamp/direct match exists (verifying timestamp consistency
    whenever ``timestamp_s`` is known).

    Args:
        camera_dir: Camera directory containing ``frames/frame_index.csv``.
        frame_rate: Extraction rate used for legacy time-grid fallback.
        frame_timestamps: DataFrame with ``frame_idx`` (and optional
            ``timestamp_s``), mapping ``{frame_idx: timestamp_s}``, or ``None``.
        ts_tol_s: Maximum timestamp difference in seconds for fuzzy timestamp
            matching (automatically tightened below half the frame interval).

    Returns:
        Dict mapping requested ``frame_idx`` (int) to frame image ``Path``.
    """
    frames_dir = Path(camera_dir) / "frames"
    index_path = frames_dir / "frame_index.csv"
    if not index_path.exists():
        return {}
    index = pd.read_csv(index_path)
    if index.empty or "image_name" not in index.columns:
        return {}

    has_ts = "timestamp_s" in index.columns
    has_fidx = "frame_idx" in index.columns
    names = index["image_name"].astype(str).tolist()
    paths = [frames_dir / n for n in names]

    ts_exact: Dict[float, Path] = {}
    idx_ts = np.zeros(0, dtype=float)
    idx_paths: List[Path] = []
    eff_tol = float(ts_tol_s)
    fallback_ts_tol = max(eff_tol, 0.5 / max(float(frame_rate), 1.0))

    if has_ts:
        ts_raw = index["timestamp_s"].to_numpy(dtype=float)
        valid_ts_mask = np.isfinite(ts_raw)
        if valid_ts_mask.any():
            valid_ts = ts_raw[valid_ts_mask]
            valid_paths = [p for p, ok in zip(paths, valid_ts_mask) if ok]
            for ts_v, p in zip(valid_ts, valid_paths):
                ts_exact[round(float(ts_v), 6)] = p
            order = np.argsort(valid_ts, kind="mergesort")
            idx_ts = valid_ts[order]
            idx_paths = [valid_paths[int(i)] for i in order]
            if idx_ts.size >= 2:
                diffs = np.diff(idx_ts)
                pos = diffs[diffs > 0.0]
                if pos.size > 0:
                    small = pos[pos <= 1.0]
                    med_dt = (
                        float(np.median(small))
                        if small.size > 0
                        else float(np.median(pos))
                    )
                    eff_tol = min(eff_tol, 0.45 * med_dt)
                    fallback_ts_tol = max(eff_tol, 0.5 * med_dt)

    direct_by_idx: Dict[int, Tuple[Path, Optional[float]]] = {}
    if has_fidx:
        fidx_raw = index["frame_idx"].to_numpy()
        ts_iter = (
            index["timestamp_s"].to_numpy(dtype=float)
            if has_ts
            else [None] * len(index)
        )
        for f_v, p, t_v in zip(fidx_raw, paths, ts_iter):
            if pd.isna(f_v):
                continue
            t_opt = (
                float(t_v) if t_v is not None and math.isfinite(float(t_v)) else None
            )
            direct_by_idx[int(f_v)] = (p, t_opt)

    grid_by_idx: Dict[int, Tuple[Path, float]] = {}
    if has_ts and frame_rate > 0:
        ts_raw = index["timestamp_s"].to_numpy(dtype=float)
        for t_v, p in zip(ts_raw, paths):
            if math.isfinite(float(t_v)):
                g_idx = int(round(float(t_v) * float(frame_rate)))
                grid_by_idx[g_idx] = (p, float(t_v))

    if frame_timestamps is None:
        if direct_by_idx:
            return {k: v[0] for k, v in direct_by_idx.items()}
        return {k: v[0] for k, v in grid_by_idx.items()}

    pairs: List[Tuple[int, Optional[float]]] = []
    if isinstance(frame_timestamps, pd.DataFrame):
        if frame_timestamps.empty or "frame_idx" not in frame_timestamps.columns:
            return {}
        if "timestamp_s" in frame_timestamps.columns:
            dedup = frame_timestamps[["frame_idx", "timestamp_s"]].drop_duplicates(
                "frame_idx"
            )
            for f_v, t_v in dedup.itertuples(index=False):
                t_opt = (
                    float(t_v) if pd.notna(t_v) and math.isfinite(float(t_v)) else None
                )
                pairs.append((int(f_v), t_opt))
        else:
            for f_v in frame_timestamps["frame_idx"].drop_duplicates():
                pairs.append((int(f_v), None))
    else:
        for f_v, t_v in frame_timestamps.items():
            t_opt = (
                float(t_v) if t_v is not None and math.isfinite(float(t_v)) else None
            )
            pairs.append((int(f_v), t_opt))

    resolved: Dict[int, Path] = {}
    for fidx_int, ts_val in pairs:
        # 1. Timestamp match against frame_index.csv FIRST (immune to grid collision).
        if has_ts and ts_val is not None:
            matched = ts_exact.get(round(ts_val, 6))
            if matched is not None:
                resolved[fidx_int] = matched
                continue
            if idx_ts.size > 0:
                pos = int(np.searchsorted(idx_ts, ts_val))
                best_i = -1
                best_d = eff_tol + 1.0
                for cand in (pos - 1, pos):
                    if 0 <= cand < idx_ts.size:
                        d = abs(float(idx_ts[cand]) - ts_val)
                        if d <= eff_tol and d < best_d:
                            best_d = d
                            best_i = cand
                if best_i >= 0:
                    resolved[fidx_int] = idx_paths[best_i]
                    continue

        # 2. Direct frame_index.csv frame_idx match (when ts absent or consistent).
        if fidx_int in direct_by_idx:
            cand_path, cand_ts = direct_by_idx[fidx_int]
            if (
                ts_val is None
                or cand_ts is None
                or abs(cand_ts - ts_val) <= fallback_ts_tol
            ):
                resolved[fidx_int] = cand_path
                continue

        # 3. Legacy round(ts * fps) time-grid fallback ONLY if no match above.
        if fidx_int in grid_by_idx:
            cand_path, cand_ts = grid_by_idx[fidx_int]
            if ts_val is None or abs(cand_ts - ts_val) <= fallback_ts_tol:
                resolved[fidx_int] = cand_path

    return resolved


def subsample_frame_indices(
    frame_indices: List[int], frame_rate: float, target_fps: float
) -> List[int]:
    """Keep every n-th time-grid frame so gaze runs at ``target_fps``.

    Args:
        frame_indices: Time-grid frame indices (``round(t * frame_rate)``).
        frame_rate: Rate of the time grid.
        target_fps: Desired gaze rate; 0 or >= frame_rate keeps all frames.

    Returns:
        The kept frame indices, in order.
    """
    if target_fps <= 0 or target_fps >= frame_rate:
        return list(frame_indices)
    step = max(1, int(round(frame_rate / target_fps)))
    return [f for f in frame_indices if f % step == 0]


def run_gazelle_inference(config: GazelleConfig) -> Dict[str, Any]:
    """Run Gazelle gaze estimation on all frames for one camera.

    Loads pose_3d and tracks_2d CSVs, extracts head bboxes, runs Gazelle
    model inference in batches, and writes gaze_heatmap.csv + gaze_heatmaps.npz.

    Args:
        config: Gazelle inference configuration.

    Returns:
        Summary dict with row counts and settings.
    """
    import torch

    camera_dir = Path(config.camera_dir)
    session_config = load_session_config(config.session_config_path)
    mapping = session_config.get_camera_mapping(config.camera_id)
    target_track_ids = {mapping.parent_track_id, mapping.child_track_id}

    # Load existing pipeline outputs
    pose_df = pd.read_csv(camera_dir / config.pose_input)
    tracks_df = pd.read_csv(camera_dir / config.tracks_input)
    if "track_id" in pose_df.columns:
        pose_df = pose_df[pose_df["track_id"].isin(target_track_ids)].copy()
    if "track_id" in tracks_df.columns:
        tracks_df = tracks_df[tracks_df["track_id"].isin(target_track_ids)].copy()

    # Extract head bounding boxes (normalized by the real frame size)
    image_width, image_height = frame_image_size(
        camera_dir, (session_config.image_width, session_config.image_height)
    )
    head_bboxes_df = extract_head_bboxes(
        pose_df,
        tracks_df,
        image_width=image_width,
        image_height=image_height,
    )
    head_bboxes_df = head_bboxes_df[
        head_bboxes_df["track_id"].isin(target_track_ids)
    ].copy()

    # Find available frames on disk (timestamp match FIRST, grid fallback last)
    resolved_paths = _resolve_frame_paths(
        camera_dir, session_config.frame_rate, head_bboxes_df
    )
    available_frames = set(resolved_paths.keys())
    head_bboxes_df = head_bboxes_df[
        head_bboxes_df["frame_idx"].isin(available_frames)
    ].copy()

    # Apply time-range filter
    t_start, t_end = resolve_time_range(
        session_config,
        config.start_s,
        config.end_s,
        config.time_block,
        camera_id=config.camera_id,
    )
    head_bboxes_df = filter_by_time_range(head_bboxes_df, t_start, t_end)

    if config.max_frames > 0:
        unique_frames = sorted(head_bboxes_df["frame_idx"].unique())[
            : config.max_frames
        ]
        head_bboxes_df = head_bboxes_df[
            head_bboxes_df["frame_idx"].isin(unique_frames)
        ].copy()

    if config.gaze_fps > 0:
        keep = subsample_frame_indices(
            sorted(head_bboxes_df["frame_idx"].unique()),
            session_config.frame_rate,
            config.gaze_fps,
        )
        head_bboxes_df = head_bboxes_df[head_bboxes_df["frame_idx"].isin(keep)].copy()

    # Resolve device and load model
    device = _resolve_device(config.device)
    print(f"Loading Gazelle model '{config.model_name}' on {device}...")
    model, transform = _load_gazelle_model(config.model_name, device)
    use_half = config.half and str(device).startswith("cuda")

    # Group head bboxes by frame for batched processing
    frame_groups = head_bboxes_df.groupby("frame_idx", sort=True)
    frame_indices = sorted(frame_groups.groups.keys())

    # Decode the next batch's images on worker threads while the GPU runs.
    from concurrent.futures import ThreadPoolExecutor

    pending = None

    result_rows: List[dict] = []
    all_heatmaps: List[np.ndarray] = []
    heatmap_keys: List[str] = []

    batch_size = max(1, config.batch_size)
    total_frames = len(frame_indices)
    print(f"Running Gazelle on {total_frames} frames (batch_size={batch_size})...")

    with ThreadPoolExecutor(max_workers=8) as pool:

        def _load_batch(idxs: List[int]) -> List[Any]:
            return list(
                pool.map(
                    lambda f: _load_frame_image(resolved_paths[f], transform), idxs
                )
            )

        if total_frames:
            pending = pool.submit(_load_batch, frame_indices[:batch_size])
        for batch_start in range(0, total_frames, batch_size):
            batch_frame_idxs = frame_indices[batch_start : batch_start + batch_size]
            batch_images = pending.result()
            next_idxs = frame_indices[
                batch_start + batch_size : batch_start + 2 * batch_size
            ]
            if next_idxs:
                pending = pool.submit(_load_batch, next_idxs)

            # Build batch tensors
            batch_bboxes: List[List[Tuple[float, float, float, float]]] = []
            batch_meta: List[List[dict]] = []

            for fidx in batch_frame_idxs:
                frame_bboxes = frame_groups.get_group(fidx)
                bboxes_for_frame: List[Tuple[float, float, float, float]] = []
                meta_for_frame: List[dict] = []
                for _, row in frame_bboxes.iterrows():
                    bboxes_for_frame.append(
                        (
                            row["head_x1"],
                            row["head_y1"],
                            row["head_x2"],
                            row["head_y2"],
                        )
                    )
                    meta_for_frame.append(
                        {
                            "frame_idx": int(row["frame_idx"]),
                            "timestamp_s": float(row["timestamp_s"]),
                            "track_id": int(row["track_id"]),
                            "head_source": row["head_source"],
                        }
                    )
                batch_bboxes.append(bboxes_for_frame)
                batch_meta.append(meta_for_frame)

            images_tensor = torch.stack(batch_images).to(device)

            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
                if use_half
                else contextlib.nullcontext()
            )
            with torch.no_grad(), autocast_ctx:
                output = model({"images": images_tensor, "bboxes": batch_bboxes})

            heatmaps = output["heatmap"]  # list of [N_people, 64, 64] tensors
            inout_scores = output.get("inout")  # list of [N_people] tensors or None

            for img_idx, meta_list in enumerate(batch_meta):
                hm = heatmaps[img_idx].float().cpu().numpy()  # [N_people, 64, 64]
                inout = (
                    inout_scores[img_idx].float().cpu().numpy()
                    if inout_scores is not None
                    else np.ones(len(meta_list), dtype=np.float32)
                )

                for person_idx, meta in enumerate(meta_list):
                    heatmap_2d = hm[person_idx]  # [64, 64]
                    peak_idx = np.unravel_index(np.argmax(heatmap_2d), heatmap_2d.shape)
                    peak_y, peak_x = peak_idx
                    peak_value = float(heatmap_2d[peak_y, peak_x])

                    # Normalize peak to [0, 1]
                    gaze_peak_x = float(peak_x) / 63.0
                    gaze_peak_y = float(peak_y) / 63.0

                    result_rows.append(
                        {
                            "frame_idx": meta["frame_idx"],
                            "timestamp_s": meta["timestamp_s"],
                            "track_id": meta["track_id"],
                            "gaze_peak_x": gaze_peak_x,
                            "gaze_peak_y": gaze_peak_y,
                            "gaze_peak_value": peak_value,
                            "inout_score": float(inout[person_idx]),
                            "head_source": meta["head_source"],
                        }
                    )

                    # Store raw heatmap for synchrony analysis (quantized uint8+f16 on save)
                    key = f"f{meta['frame_idx']:06d}_t{meta['track_id']}"
                    all_heatmaps.append(heatmap_2d.astype(np.float32, copy=False))
                    heatmap_keys.append(key)

            if (
                batch_start // batch_size + 1
            ) % 10 == 0 or batch_start + batch_size >= total_frames:
                processed = min(batch_start + batch_size, total_frames)
                print(f"  Processed {processed}/{total_frames} frames")

    # Write outputs
    gaze_df = pd.DataFrame(result_rows, columns=GAZE_HEATMAP_COLUMNS)
    gaze_csv_path = camera_dir / config.output_csv
    gaze_df.to_csv(gaze_csv_path, index=False)

    # Save raw heatmaps as uint8 + float16 per-map scales (uncompressed NPZ)
    if all_heatmaps:
        npz_path = camera_dir / config.output_npz
        save_gaze_heatmaps(npz_path, all_heatmaps, heatmap_keys)
        npz_size_mb = npz_path.stat().st_size / (1024 * 1024)
    else:
        npz_size_mb = 0.0

    summary = {
        "model_name": config.model_name,
        "device": device,
        "batch_size": config.batch_size,
        "gaze_fps": config.gaze_fps or session_config.frame_rate,
        "half_precision": use_half,
        "total_frames": total_frames,
        "total_gaze_rows": len(gaze_df),
        "heatmap_npz_size_mb": round(npz_size_mb, 1),
        "output_csv": str(gaze_csv_path),
    }
    summary_path = camera_dir / "gaze_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(gaze_df)} gaze rows to {gaze_csv_path}")
    print(f"Wrote heatmaps ({npz_size_mb:.1f} MB) to {camera_dir / config.output_npz}")

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for gaze-infer."""
    parser = argparse.ArgumentParser(
        prog="gaze-infer",
        description="Run Gazelle gaze estimation on video frames.",
    )
    parser.add_argument("--camera-dir", required=True, type=str)
    parser.add_argument("--session-config", required=True, type=str)
    parser.add_argument("--camera-id", default="camera_a", type=str)
    parser.add_argument("--device", default="auto", type=str)
    parser.add_argument(
        "--model-name",
        default="gazelle_dinov2_vitl14_inout",
        type=str,
        choices=[
            "gazelle_dinov2_vitb14",
            "gazelle_dinov2_vitl14",
            "gazelle_dinov2_vitb14_inout",
            "gazelle_dinov2_vitl14_inout",
        ],
    )
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument(
        "--gaze-fps",
        default=0.0,
        type=float,
        help="Run gaze on this many frames per second (0 = every frame).",
    )
    parser.add_argument(
        "--full-precision",
        action="store_true",
        help="Disable half precision on GPU.",
    )
    parser.add_argument(
        "--max-frames",
        default=0,
        type=int,
        help="Limit to first N frames (0 = all frames).",
    )
    parser.add_argument("--pose-input", default="pose_3d.csv", type=str)
    parser.add_argument("--tracks-input", default="tracks_2d.csv", type=str)
    parser.add_argument("--output-csv", default="gaze_heatmap.csv", type=str)
    parser.add_argument("--output-npz", default="gaze_heatmaps.npz", type=str)
    add_time_range_args(parser)
    return parser


def main() -> None:
    """CLI entry point for gaze-infer."""
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = GazelleConfig(
        camera_dir=args.camera_dir,
        session_config_path=args.session_config,
        camera_id=args.camera_id,
        device=args.device,
        model_name=args.model_name,
        batch_size=args.batch_size,
        max_frames=args.max_frames,
        start_s=args.start_s,
        end_s=args.end_s,
        time_block=args.time_block,
        pose_input=args.pose_input,
        tracks_input=args.tracks_input,
        output_csv=args.output_csv,
        output_npz=args.output_npz,
        gaze_fps=args.gaze_fps,
        half=not args.full_precision,
    )
    run_gazelle_inference(cfg)


if __name__ == "__main__":
    main()

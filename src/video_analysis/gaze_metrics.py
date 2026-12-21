"""Per-block gaze metrics: gaze categories and convergence.

Computes gaze category proportions and gaze convergence scores
for parent-child dyads, then generates per-block comparison plots.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaze_analysis.config import SessionBlock, frame_image_size, load_session_config
from gaze_analysis.gaze_categories import (
    CATEGORIES,
    CATEGORY_COLORS,
    build_frame_table,
    category_shares,
    chance_shares,
    chance_shift_rows,
    gaze_categories,
    load_gaze_heatmaps,
    prenormalize_heatmaps,
)
from gaze_analysis.gazelle_runner import _resolve_frame_paths
from gaze_analysis.head_bbox import extract_head_bboxes
from gaze_analysis.synchrony import _overlap_pairs_from_prenorm

# ---------------------------------------------------------------------------
# Nature journal style
# ---------------------------------------------------------------------------

plt.rcParams.update(
    {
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
)

# Colorblind-safe block colors (match pose_metrics)
BLOCK_COLORS = {
    "grocery": "#2196F3",
    "synchrony": "#4CAF50",
    "storybook": "#FF9800",
}

# Gaze category colors
CATEGORY_ORDER = CATEGORIES
_PART_SUFFIX = re.compile(r"_part\d+$")


def _block_color(block: SessionBlock) -> str:
    """Resolve a block's plot color, honoring block.color and *_partN prefixes."""
    if block.color and block.color not in ("gray", "#999", "#999999"):
        return block.color
    base = _PART_SUFFIX.sub("", str(block.name))
    return BLOCK_COLORS.get(block.name, BLOCK_COLORS.get(base, block.color or "#999"))


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def _box_center(box: Any) -> Optional[tuple[float, float]]:
    """Return ``(cx, cy)`` for a valid 4-tuple pixel box, or None."""
    if box is None or (isinstance(box, float) and np.isnan(box)):
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if not (
        np.isfinite(x1) and np.isfinite(y1) and np.isfinite(x2) and np.isfinite(y2)
    ):
        return None
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _attach_depth_columns(
    frames: pd.DataFrame,
    depth_maps_by_frame: Dict[int, np.ndarray],
    *,
    patch_radius_px: int = 4,
    image_size: Optional[tuple[int, int]] = None,
) -> pd.DataFrame:
    """Attach metric depth columns ``p_gaze_z_m``, ``c_gaze_z_m``, ``p_z_m``, ``c_z_m``."""
    from gaze_analysis.depth_metric import sample_depth_patch

    if frames.empty or not depth_maps_by_frame:
        return frames

    out = frames.copy()
    n = len(out)
    p_gaze_z = np.full(n, np.nan, dtype=np.float64)
    c_gaze_z = np.full(n, np.nan, dtype=np.float64)
    p_z = np.full(n, np.nan, dtype=np.float64)
    c_z = np.full(n, np.nan, dtype=np.float64)

    for i, row in enumerate(out.itertuples(index=False)):
        dmap = depth_maps_by_frame.get(int(row.frame_idx))
        if dmap is None:
            continue
        dm_h, dm_w = dmap.shape[:2]
        if image_size is not None and image_size[0] > 0 and image_size[1] > 0:
            sx = dm_w / float(image_size[0])
            sy = dm_h / float(image_size[1])
        else:
            sx = 1.0
            sy = 1.0
        eff_rad = (
            max(1, int(round(patch_radius_px * min(sx, sy))))
            if patch_radius_px > 0
            else 0
        )
        p_gaze_z[i] = sample_depth_patch(
            dmap,
            float(row.p_gx) * sx,
            float(row.p_gy) * sy,
            radius_px=eff_rad,
        )
        c_gaze_z[i] = sample_depth_patch(
            dmap,
            float(row.c_gx) * sx,
            float(row.c_gy) * sy,
            radius_px=eff_rad,
        )
        p_pt = _box_center(row.p_head) or _box_center(row.p_body)
        if p_pt is not None:
            p_z[i] = sample_depth_patch(
                dmap, p_pt[0] * sx, p_pt[1] * sy, radius_px=eff_rad
            )
        c_pt = _box_center(row.c_head) or _box_center(row.c_body)
        if c_pt is not None:
            c_z[i] = sample_depth_patch(
                dmap, c_pt[0] * sx, c_pt[1] * sy, radius_px=eff_rad
            )

    out["p_gaze_z_m"] = p_gaze_z
    out["c_gaze_z_m"] = c_gaze_z
    out["p_z_m"] = p_z
    out["c_z_m"] = c_z
    return out


def _infer_camera_fps(camera_dir: Path, idx_df: pd.DataFrame) -> float:
    """Infer extraction frame rate from extraction_info.json or frame_index.csv."""
    info_path = Path(camera_dir) / "frames" / "extraction_info.json"
    if info_path.is_file():
        try:
            payload = json.loads(info_path.read_text(encoding="utf-8"))
            fps = float(payload.get("achieved_fps") or payload.get("fps") or 0.0)
            if fps > 0.0:
                return fps
        except Exception:
            pass
    if "timestamp_s" in idx_df.columns and len(idx_df) >= 2:
        ts = np.sort(idx_df["timestamp_s"].to_numpy(dtype=float))
        diffs = np.diff(ts)
        pos = diffs[np.isfinite(diffs) & (diffs > 0.0)]
        if pos.size > 0:
            small = pos[pos <= 1.0]
            dt = float(np.median(small)) if small.size > 0 else float(np.median(pos))
            if dt > 0.0:
                return 1.0 / dt
    return 5.0


def _predict_depth_maps_for_frames(
    camera_dir: Path,
    frame_indices: List[int],
    *,
    frame_timestamps: Optional[Dict[int, float]] = None,
    frame_rate: Optional[float] = None,
    depth_model: Optional[str | Path] = None,
    device: str = "auto",
    batch_size: int = 16,
) -> Dict[int, np.ndarray]:
    """Lazily load DA3METRIC-LARGE and predict metric depth maps for ``frame_indices``."""
    if not frame_indices:
        return {}
    frames_dir = Path(camera_dir) / "frames"
    index_csv = frames_dir / "frame_index.csv"
    if not index_csv.exists():
        raise FileNotFoundError(
            f"--depth-gate requested but frame index is missing: {index_csv}"
        )

    import cv2

    from gaze_analysis.depth_metric import (
        DEFAULT_DA3_MODEL,
        load_da3_metric_large,
        predict_metric_depth_batch,
    )
    from video_inference.device import resolve_device

    idx_df = pd.read_csv(index_csv)
    eff_fps = (
        float(frame_rate)
        if frame_rate is not None and float(frame_rate) > 0.0
        else _infer_camera_fps(camera_dir, idx_df)
    )
    unique_fidxs = sorted(set(int(f) for f in frame_indices))
    query_map: Dict[int, Optional[float]] = {
        f: (frame_timestamps.get(f) if frame_timestamps is not None else None)
        for f in unique_fidxs
    }
    resolved_paths = _resolve_frame_paths(camera_dir, eff_fps, query_map)

    ordered_fidxs: List[int] = []
    images: List[np.ndarray] = []
    for fidx in unique_fidxs:
        img_path = resolved_paths.get(fidx)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ordered_fidxs.append(fidx)
        images.append(img)

    if not images:
        return {}

    resolved = resolve_device(device)
    if resolved == "cuda":
        resolved = "cuda:0"
    weights_path = DEFAULT_DA3_MODEL if depth_model is None else depth_model
    model = load_da3_metric_large(weights_path, device=resolved)
    depth_maps = predict_metric_depth_batch(
        model,
        images,
        batch_size=batch_size,
        device=resolved,
    )
    return dict(zip(ordered_fidxs, depth_maps))


def compute_per_block_gaze_metrics(
    gaze_df: pd.DataFrame,
    pose_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    heatmaps: np.ndarray,
    hm_keys: List[str],
    blocks: List[SessionBlock],
    parent_id: int = 0,
    child_id: int = 1,
    image_width: int = 854,
    image_height: int = 480,
    *,
    depth_gate: bool = False,
    depth_model: Optional[str | Path] = None,
    delta_z_m: float = 0.20,
    camera_dir: Optional[Path] = None,
    depth_maps_by_frame: Optional[Dict[int, np.ndarray]] = None,
    depth_cache_path: Optional[Path] = None,
    save_depth_cache_path: Optional[Path] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Compute gaze categories and convergence per block.

    Args:
        gaze_df: Gaze CSV DataFrame (gaze_heatmap.csv schema).
        pose_df: Pose DataFrame for head bbox extraction.
        tracks_df: Tracks DataFrame for head bbox fallback.
        heatmaps: Raw heatmap array [N, 64, 64] from npz.
        hm_keys: Heatmap keys matching heatmap indices.
        blocks: Session block definitions.
        parent_id: Parent track ID.
        child_id: Child track ID.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.
        depth_gate: Opt-in 3D metric depth gating of partner-looking gaze hits.
        depth_model: Optional local path to DA3METRIC-LARGE weights.
        delta_z_m: Maximum ``|Z_gaze - Z_partner|`` in meters when
            ``depth_gate=True`` (default ``0.20``).
        camera_dir: Camera directory containing ``frames/`` (used to lazily run
            DA3METRIC-LARGE when ``depth_gate=True`` and ``depth_maps_by_frame``
            is not supplied).
        depth_maps_by_frame: Optional precomputed ``{frame_idx: depth_map}``
            dict (pure-CPU path for tests or cached depth).
        depth_cache_path: Optional path to a precomputed ``depth_cache.npz``
            (reused when present to avoid a redundant DA3METRIC-LARGE pass).
        save_depth_cache_path: Optional path to save freshly predicted depth
            maps into a compact ``depth_cache.npz`` for downstream sharing.
        device: Torch device string when lazily loading DA3METRIC-LARGE.

    Returns:
        Dict with keys: categories_df, convergence_df, block_stats.
    """
    all_categories: List[pd.DataFrame] = []
    all_convergence: List[pd.DataFrame] = []
    block_stats: List[Dict[str, Any]] = []

    # Extract head bboxes once for all frames
    head_bboxes_df = extract_head_bboxes(pose_df, tracks_df, image_width, image_height)

    resolved_depth_maps = depth_maps_by_frame
    if depth_gate and resolved_depth_maps is None and depth_cache_path is not None:
        cache_p = Path(depth_cache_path)
        if cache_p.is_file():
            from gaze_analysis.depth_metric import load_depth_cache

            resolved_depth_maps = load_depth_cache(cache_p, resize_to_orig=False)

    if depth_gate and resolved_depth_maps is None and camera_dir is not None:
        needed_frames: set[int] = set()
        needed_frame_ts: Dict[int, float] = {}
        for block in blocks:
            blk = gaze_df[
                (gaze_df["timestamp_s"] >= block.start_s)
                & (gaze_df["timestamp_s"] <= block.end_s)
            ]
            if not blk.empty:
                for fidx_v, ts_v in (
                    blk[["frame_idx", "timestamp_s"]]
                    .drop_duplicates("frame_idx")
                    .itertuples(index=False)
                ):
                    fi = int(fidx_v)
                    needed_frames.add(fi)
                    needed_frame_ts[fi] = float(ts_v)
        resolved_depth_maps = _predict_depth_maps_for_frames(
            Path(camera_dir),
            sorted(needed_frames),
            frame_timestamps=needed_frame_ts,
            depth_model=depth_model,
            device=device,
        )
        if save_depth_cache_path is not None and resolved_depth_maps:
            from gaze_analysis.depth_metric import save_depth_cache

            save_depth_cache(Path(save_depth_cache_path), resolved_depth_maps)
    elif (
        depth_gate
        and resolved_depth_maps
        and save_depth_cache_path is not None
        and not Path(save_depth_cache_path).is_file()
    ):
        from gaze_analysis.depth_metric import save_depth_cache

        save_depth_cache(Path(save_depth_cache_path), resolved_depth_maps)

    # Pre-normalize heatmaps ONCE in float32 (reused across all blocks & chance).
    hm_norm = np.zeros((0, 0), dtype=np.float32)
    hm_valid = np.zeros((0,), dtype=bool)
    parent_hm_by_frame: Dict[int, int] = {}
    child_hm_by_frame: Dict[int, int] = {}
    if heatmaps.size > 0 and hm_keys:
        hm_norm, hm_valid = prenormalize_heatmaps(heatmaps)
        p_suffix = f"_t{parent_id}"
        c_suffix = f"_t{child_id}"
        for i, key in enumerate(hm_keys):
            k_str = str(key)
            if k_str.endswith(p_suffix):
                parent_hm_by_frame[int(k_str[1 : -len(p_suffix)])] = i
            elif k_str.endswith(c_suffix):
                child_hm_by_frame[int(k_str[1 : -len(c_suffix)])] = i

    for block in blocks:
        # Filter gaze data to block
        block_gaze = gaze_df[
            (gaze_df["timestamp_s"] >= block.start_s)
            & (gaze_df["timestamp_s"] <= block.end_s)
        ].copy()

        if block_gaze.empty:
            continue

        # Filter head bboxes to block frames
        block_frames = set(int(f) for f in block_gaze["frame_idx"].unique())
        block_heads = head_bboxes_df[
            head_bboxes_df["frame_idx"].isin(block_frames)
        ].copy()

        # Gaze categories from gaze points vs the other person's boxes.
        frames = build_frame_table(
            block_gaze,
            block_heads,
            tracks_df[tracks_df["frame_idx"].isin(block_frames)],
            (image_width, image_height),
            parent_id,
            child_id,
        )
        if depth_gate and resolved_depth_maps and not frames.empty:
            frames = _attach_depth_columns(
                frames,
                resolved_depth_maps,
                image_size=(image_width, image_height),
            )
        cat_df = (
            gaze_categories(
                frames,
                depth_gate=depth_gate,
                delta_z_m=delta_z_m,
                image_size=(image_width, image_height),
            )
            if not frames.empty
            else pd.DataFrame()
        )
        if not cat_df.empty:
            cat_df["block"] = block.name
            all_categories.append(cat_df)

        # Gaze convergence (from pre-normalized heatmaps — zero redundant medians)
        if hm_norm.shape[0] > 0:
            paired_frames = sorted(
                f
                for f in block_frames
                if f in parent_hm_by_frame and f in child_hm_by_frame
            )
            if paired_frames:
                p_idx = np.fromiter(
                    (parent_hm_by_frame[f] for f in paired_frames),
                    dtype=np.intp,
                    count=len(paired_frames),
                )
                c_idx = np.fromiter(
                    (child_hm_by_frame[f] for f in paired_frames),
                    dtype=np.intp,
                    count=len(paired_frames),
                )
                scores = _overlap_pairs_from_prenorm(hm_norm, hm_valid, p_idx, c_idx)
                ts_lookup = dict(
                    zip(
                        block_gaze["frame_idx"].astype(int).to_numpy(),
                        block_gaze["timestamp_s"].to_numpy(dtype=float),
                    )
                )
                conv_df = pd.DataFrame(
                    {
                        "frame_idx": np.asarray(paired_frames, dtype=np.int64),
                        "gaze_convergence_score": scores.astype(np.float64),
                        "block": block.name,
                        "timestamp_s": [
                            ts_lookup.get(f, np.nan) for f in paired_frames
                        ],
                    }
                )
                all_convergence.append(conv_df)

        # Per-block summary
        stats: Dict[str, Any] = {"block": block.name}
        shift = chance_shift_rows(frames) if not frames.empty else 0
        if not cat_df.empty:
            stats["n_frames"] = len(cat_df)
            stats.update(category_shares(cat_df["gaze_category"]))
            # Chance level: the same block with the child's gaze shifted in
            # time, so only seating positions and box sizes remain.
            if shift > 0:  # blocks under 40 s of tracked data get no chance level
                for key, value in chance_shares(
                    frames,
                    shift,
                    smooth=True,
                    depth_gate=depth_gate,
                    delta_z_m=delta_z_m,
                    image_size=(image_width, image_height),
                ).items():
                    stats[key.replace("_pct", "_chance_pct")] = value
        if all_convergence and all_convergence[-1]["block"].iloc[0] == block.name:
            conv_vals = all_convergence[-1]["gaze_convergence_score"]
            stats["convergence_mean"] = float(conv_vals.mean())
            stats["convergence_std"] = float(conv_vals.std())
            stats["convergence_n_frames"] = len(conv_vals)
            if shift > 0:
                stats["convergence_chance"] = _chance_convergence(
                    heatmaps,
                    hm_keys,
                    block_frames,
                    parent_id,
                    child_id,
                    _prenormalized=(hm_norm, hm_valid),
                    _parent_by_frame=parent_hm_by_frame,
                    _child_by_frame=child_hm_by_frame,
                )
        block_stats.append(stats)

    categories_df = (
        pd.concat(all_categories, ignore_index=True)
        if all_categories
        else pd.DataFrame()
    )
    convergence_df = (
        pd.concat(all_convergence, ignore_index=True)
        if all_convergence
        else pd.DataFrame()
    )

    return {
        "categories_df": categories_df,
        "convergence_df": convergence_df,
        "block_stats": block_stats,
    }


compute_gaze_metrics = compute_per_block_gaze_metrics


def _chance_convergence(
    heatmaps: np.ndarray,
    hm_keys: List[str],
    block_frames: set,
    parent_id: int,
    child_id: int,
    shift_frac: float = 0.5,
    *,
    _prenormalized: Optional[tuple[np.ndarray, np.ndarray]] = None,
    _parent_by_frame: Optional[Dict[int, int]] = None,
    _child_by_frame: Optional[Dict[int, int]] = None,
) -> Optional[float]:
    """Mean heatmap overlap when the child's maps are shifted in time.

    Args:
        heatmaps: All heatmaps.
        hm_keys: Keys ``f{frame}_t{track}`` matching ``heatmaps``.
        block_frames: Frames in this block.
        parent_id: Parent track ID.
        child_id: Child track ID.
        shift_frac: Shift as a fraction of the block's paired frames.

    Returns:
        Mean overlap at chance, or None without paired frames.
    """
    if _parent_by_frame is not None and _child_by_frame is not None:
        p_map = _parent_by_frame
        c_map = _child_by_frame
    else:
        p_suffix = f"_t{parent_id}"
        c_suffix = f"_t{child_id}"
        p_map = {}
        c_map = {}
        for i, k in enumerate(hm_keys):
            ks = str(k)
            if ks.endswith(p_suffix):
                p_map[int(ks[1 : -len(p_suffix)])] = i
            elif ks.endswith(c_suffix):
                c_map[int(ks[1 : -len(c_suffix)])] = i

    frames = sorted(int(f) for f in block_frames if int(f) in p_map and int(f) in c_map)
    if len(frames) < 2:
        return None
    shift = max(1, int(len(frames) * shift_frac))
    n = len(frames)
    p_idx = np.fromiter((p_map[f] for f in frames), dtype=np.intp, count=n)
    c_idx = np.fromiter(
        (c_map[frames[(i + shift) % n]] for i in range(n)), dtype=np.intp, count=n
    )
    if _prenormalized is not None:
        norm_flat, valid_mask = _prenormalized
        scores = _overlap_pairs_from_prenorm(norm_flat, valid_mask, p_idx, c_idx)
    else:
        used, inv = np.unique(np.concatenate([p_idx, c_idx]), return_inverse=True)
        norm_flat, valid_mask = prenormalize_heatmaps(heatmaps[used])
        scores = _overlap_pairs_from_prenorm(norm_flat, valid_mask, inv[:n], inv[n:])
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_gaze_categories_per_block(
    categories_df: pd.DataFrame,
    blocks: List[SessionBlock],
    output_path: Path,
) -> None:
    """Figure 3: Gaze categories — stacked bar chart per block.

    Args:
        categories_df: Per-frame gaze categories with 'block' column.
        blocks: Session block definitions.
        output_path: Base path for output (without extension).
    """
    block_names = [b.name for b in blocks if b.name in categories_df["block"].unique()]
    if not block_names:
        return

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    x = np.arange(len(block_names))

    # Compute proportions per block
    bottom = np.zeros(len(block_names))
    for cat in CATEGORY_ORDER:
        proportions = []
        for name in block_names:
            block_data = categories_df[categories_df["block"] == name]
            total = len(block_data)
            count = len(block_data[block_data["gaze_category"] == cat])
            proportions.append(count / total if total > 0 else 0)
        proportions = np.array(proportions)

        ax.bar(
            x,
            proportions,
            bottom=bottom,
            color=CATEGORY_COLORS[cat],
            alpha=0.85,
            label=cat.replace("_", " ").title(),
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += proportions

    ax.set_xticks(x)
    ax.set_xticklabels([n.capitalize() for n in block_names])
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1)
    ax.legend(
        loc="lower right",
        fontsize=9,
        framealpha=0.9,
    )

    fig.suptitle(
        "Gaze Category Proportions by Interaction Context",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(str(output_path) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(output_path) + ".svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[gaze-metrics] saved {output_path}.png/.svg")


def plot_gaze_convergence_per_block(
    convergence_df: pd.DataFrame,
    blocks: List[SessionBlock],
    output_path: Path,
) -> None:
    """Figure 4: Gaze convergence — boxplot + per-block time series.

    Args:
        convergence_df: Per-frame convergence with 'block' column.
        blocks: Session block definitions.
        output_path: Base path for output (without extension).
    """
    present = set(convergence_df["block"].unique())
    shown = [b for b in blocks if b.name in present]
    block_names = [b.name for b in shown]
    n_blocks = len(block_names)
    if n_blocks == 0:
        return

    fig, axes = plt.subplots(
        1,
        n_blocks + 1,
        figsize=(4 + 3.5 * n_blocks, 4),
        gridspec_kw={"width_ratios": [1.2] + [1] * n_blocks},
    )

    # Left panel: boxplot comparison
    ax_box = axes[0]
    box_data = [
        convergence_df[convergence_df["block"] == name]["gaze_convergence_score"].values
        for name in block_names
    ]
    colors = [_block_color(b) for b in shown]
    bp = ax_box.boxplot(
        box_data, tick_labels=block_names, patch_artist=True, widths=0.6
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax_box.set_ylabel("Gaze convergence\n(Heatmap Overlap)")
    ax_box.set_title("Per-block comparison")
    ax_box.set_ylim(0, 1)

    # Right panels: per-block time series
    for i, block in enumerate(shown):
        name = block.name
        ax = axes[i + 1]
        block_data = convergence_df[convergence_df["block"] == name].sort_values(
            "timestamp_s"
        )
        color = _block_color(block)

        t_rel = block_data["timestamp_s"] - block.start_s

        ax.plot(
            t_rel,
            block_data["gaze_convergence_score"],
            color=color,
            alpha=0.3,
            linewidth=0.5,
        )
        # Rolling mean
        window = min(30, len(block_data) // 4) if len(block_data) > 10 else 1
        if window > 1:
            rolling = (
                block_data["gaze_convergence_score"].rolling(window, center=True).mean()
            )
            ax.plot(t_rel, rolling, color=color, linewidth=1.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Time in block (s)")
        ax.set_title(name.capitalize())
        if i > 0:
            ax.set_yticklabels([])

    fig.suptitle(
        "Parent-Child Gaze Convergence",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(str(output_path) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(output_path) + ".svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[gaze-metrics] saved {output_path}.png/.svg")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="video-gaze-metrics",
        description="Compute per-block gaze categories and convergence.",
    )
    parser.add_argument("--camera-dir", required=True, type=str)
    parser.add_argument("--session-config", required=True, type=str)
    parser.add_argument("--camera-id", default="camera_a", type=str)
    parser.add_argument("--gaze-csv", default="gaze_heatmap.csv", type=str)
    parser.add_argument("--gaze-npz", default="gaze_heatmaps.npz", type=str)
    parser.add_argument("--pose-input", default="pose_3d_smooth.csv", type=str)
    parser.add_argument("--tracks-input", default="tracks_2d_smooth.csv", type=str)
    parser.add_argument(
        "--depth-gate",
        action="store_true",
        default=False,
        help="Opt-in 3D metric depth gating of partner-looking gaze hits (DA3METRIC-LARGE).",
    )
    parser.add_argument(
        "--depth-model",
        default=None,
        type=str,
        help="Optional local path or directory for DA3METRIC-LARGE weights.",
    )
    parser.add_argument(
        "--delta-z-m",
        default=0.20,
        type=float,
        help="Max |Z_gaze - Z_partner| in meters when --depth-gate is enabled.",
    )
    parser.add_argument(
        "--depth-cache",
        default=None,
        type=str,
        help="Optional precomputed depth_cache.npz to reuse when --depth-gate is enabled.",
    )
    parser.add_argument(
        "--save-depth-cache",
        default=None,
        type=str,
        help="Optional output path to save predicted depth maps as depth_cache.npz.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        type=str,
        help="Device for optional DA3METRIC-LARGE inference (auto, cuda, cpu).",
    )
    return parser


def _resolve_cache_path(camera_dir: Path, raw: Optional[str]) -> Optional[Path]:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (camera_dir / p)


def main() -> None:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()

    camera_dir = Path(args.camera_dir)
    config = load_session_config(args.session_config)
    mapping = config.get_camera_mapping(args.camera_id)
    blocks = config.blocks_for_camera(args.camera_id)

    # Load data
    gaze_df = pd.read_csv(camera_dir / args.gaze_csv)
    pose_df = pd.read_csv(camera_dir / args.pose_input)
    tracks_df = pd.read_csv(camera_dir / args.tracks_input)
    print(f"[gaze-metrics] loaded {len(gaze_df)} gaze rows")

    # Load heatmaps (supports uint8+f16 scale and legacy f16/f32 NPZ)
    npz_path = camera_dir / args.gaze_npz
    if npz_path.exists():
        heatmaps, hm_keys = load_gaze_heatmaps(npz_path)
        print(f"[gaze-metrics] loaded {len(heatmaps)} heatmaps")
    else:
        heatmaps = np.array([])
        hm_keys = []

    image_width, image_height = frame_image_size(
        camera_dir, (config.image_width, config.image_height)
    )
    results = compute_per_block_gaze_metrics(
        gaze_df,
        pose_df,
        tracks_df,
        heatmaps,
        hm_keys,
        blocks,
        parent_id=mapping.parent_track_id,
        child_id=mapping.child_track_id,
        image_width=image_width,
        image_height=image_height,
        depth_gate=args.depth_gate,
        depth_model=args.depth_model,
        delta_z_m=args.delta_z_m,
        camera_dir=camera_dir,
        depth_cache_path=_resolve_cache_path(camera_dir, args.depth_cache),
        save_depth_cache_path=_resolve_cache_path(camera_dir, args.save_depth_cache),
        device=args.device,
    )

    # Save CSVs
    if not results["categories_df"].empty:
        cat_path = camera_dir / "gaze_metrics_categories.csv"
        results["categories_df"].to_csv(cat_path, index=False)
        print(f"[gaze-metrics] wrote {cat_path} ({len(results['categories_df'])} rows)")

    if not results["convergence_df"].empty:
        conv_path = camera_dir / "gaze_metrics_convergence.csv"
        results["convergence_df"].to_csv(conv_path, index=False)
        print(
            f"[gaze-metrics] wrote {conv_path} ({len(results['convergence_df'])} rows)"
        )

    # Save summary JSON
    summary_path = camera_dir / "gaze_metrics_summary.json"
    summary_path.write_text(
        json.dumps(results["block_stats"], indent=2), encoding="utf-8"
    )
    print(f"[gaze-metrics] wrote {summary_path}")

    # Print summary
    for stats in results["block_stats"]:
        block = stats["block"]
        n = stats.get("n_frames", 0)
        mg = stats.get("mutual_gaze_pct", 0)
        ja = stats.get("joint_attention_pct", 0)
        conv = stats.get("convergence_mean", 0)
        print(
            f"  {block:12s}: n={n}, mutual_gaze={mg:.1f}%, "
            f"joint_attn={ja:.1f}%, convergence={conv:.3f}"
        )

    # Generate plots
    if not results["categories_df"].empty:
        plot_gaze_categories_per_block(
            results["categories_df"], blocks, camera_dir / "gaze_categories"
        )

    if not results["convergence_df"].empty:
        plot_gaze_convergence_per_block(
            results["convergence_df"], blocks, camera_dir / "gaze_convergence"
        )


if __name__ == "__main__":
    main()

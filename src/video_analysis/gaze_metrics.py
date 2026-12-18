"""Per-block gaze metrics: gaze categories and convergence."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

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
    heatmap_overlap,
)
from gaze_analysis.head_bbox import extract_head_bboxes
from gaze_analysis.synchrony import compute_gaze_convergence
from video_analysis._common import (
    BLOCK_COLORS,
    JOURNAL_STYLE,
    build_cli_parser,
    plot_block_boxplot_and_timeseries,
    save_figure,
    slice_time,
    write_csv_or_empty,
    write_json,
)

CATEGORY_ORDER = CATEGORIES
CATEGORIES_TABLE_COLUMNS = ["frame_idx", "timestamp_s", "gaze_category", "block"]
CONVERGENCE_TABLE_COLUMNS = [
    "frame_idx",
    "gaze_convergence_score",
    "block",
    "timestamp_s",
]


def _index_heatmaps(
    hm_keys: List[str],
) -> Tuple[Dict[str, int], Dict[int, List[Tuple[int, str]]]]:
    hm_idx: Dict[str, int] = {}
    by_f: Dict[int, List[Tuple[int, str]]] = {}
    for i, raw in enumerate(hm_keys):
        k = str(raw)
        hm_idx[k] = i
        by_f.setdefault(int(k.split("_t")[0][1:]), []).append((i, k))
    return hm_idx, by_f


def _chance_convergence(
    heatmaps: np.ndarray,
    hm_keys_or_index: List[str] | Mapping[str, int],
    block_frames: set,
    parent_id: int,
    child_id: int,
    shift_rows: Optional[int] = None,
    max_shifts: int = 5,
) -> Optional[float]:
    idx = (
        hm_keys_or_index
        if isinstance(hm_keys_or_index, Mapping)
        else {str(k): i for i, k in enumerate(hm_keys_or_index)}
    )
    frames = sorted(
        f
        for f in block_frames
        if f"f{f:06d}_t{parent_id}" in idx and f"f{f:06d}_t{child_id}" in idx
    )
    n = len(frames)
    if n < 2:
        return None
    if shift_rows and shift_rows > 0:
        lo = shift_rows % n or n // 2
        hi = max(lo, n - lo)
        raw = (
            np.linspace(lo, hi, max_shifts).round().astype(int)
            if hi > lo
            else np.array([lo])
        )
        shifts = sorted({int(s) for s in raw if 0 < s < n})
    else:
        shifts = [max(1, n // 2)]
    p_maps = [heatmaps[idx[f"f{f:06d}_t{parent_id}"]] for f in frames]
    c_maps = [heatmaps[idx[f"f{f:06d}_t{child_id}"]] for f in frames]
    vals = [
        heatmap_overlap(p_maps[i], c_maps[(i + s) % n])
        for s in shifts
        for i in range(n)
    ]
    return float(np.mean(vals)) if vals else None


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
) -> Dict[str, Any]:
    """Compute gaze categories and convergence per block."""
    all_cat, all_conv, block_stats = [], [], []
    heads = extract_head_bboxes(pose_df, tracks_df, image_width, image_height)
    hm_idx, hm_by_f = _index_heatmaps(hm_keys) if heatmaps.size > 0 else ({}, {})

    for blk in blocks:
        bg = slice_time(gaze_df, blk.start_s, blk.end_s).copy()
        if bg.empty:
            continue
        bf = {int(f) for f in bg["frame_idx"].unique()}
        bh = heads[heads["frame_idx"].isin(bf)].copy()
        bt = tracks_df[tracks_df["frame_idx"].isin(bf)]
        frames = build_frame_table(
            bg, bh, bt, (image_width, image_height), parent_id, child_id
        )
        cat_df = gaze_categories(frames) if not frames.empty else pd.DataFrame()
        if not cat_df.empty:
            all_cat.append(cat_df.assign(block=blk.name))

        conv_df = pd.DataFrame()
        if heatmaps.size > 0:
            picked = [item for f in sorted(bf) for item in hm_by_f.get(f, ())]
            if picked:
                hms = heatmaps[[i for i, _ in picked]]
                conv_df = compute_gaze_convergence(
                    hms, [k for _, k in picked], parent_id, child_id
                )
                if not conv_df.empty:
                    tmap = dict(
                        zip(bg["frame_idx"].to_numpy(), bg["timestamp_s"].to_numpy())
                    )
                    conv_df = conv_df.assign(
                        block=blk.name, timestamp_s=conv_df["frame_idx"].map(tmap)
                    )
                    all_conv.append(conv_df)

        st: Dict[str, Any] = {"block": blk.name}
        sh = chance_shift_rows(frames) if not frames.empty else 0
        if not cat_df.empty:
            st.update(n_frames=len(cat_df), **category_shares(cat_df["gaze_category"]))
            if sh > 0:
                st.update(
                    {
                        k.replace("_pct", "_chance_pct"): v
                        for k, v in chance_shares(frames, sh).items()
                    }
                )
        if not conv_df.empty:
            vals = conv_df["gaze_convergence_score"]
            sv = float(vals.std()) if len(vals) > 1 else None
            st["convergence_mean"] = float(vals.mean())
            st["convergence_std"] = sv if sv is not None and np.isfinite(sv) else None
            st["convergence_n_frames"] = len(vals)
            if sh > 0:
                st["convergence_chance"] = _chance_convergence(
                    heatmaps, hm_idx, bf, parent_id, child_id, shift_rows=sh
                )
        block_stats.append(st)

    return {
        "categories_df": (
            pd.concat(all_cat, ignore_index=True) if all_cat else pd.DataFrame()
        ),
        "convergence_df": (
            pd.concat(all_conv, ignore_index=True) if all_conv else pd.DataFrame()
        ),
        "block_stats": block_stats,
    }


def plot_gaze_categories_per_block(
    categories_df: pd.DataFrame, blocks: List[SessionBlock], output_path: Path
) -> None:
    """Figure 3: Gaze categories — stacked bar chart per block."""
    names = [b.name for b in blocks if b.name in categories_df["block"].unique()]
    if not names:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(JOURNAL_STYLE):
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        x, bottom = np.arange(len(names)), np.zeros(len(names))
        for cat in CATEGORY_ORDER:
            props = np.array(
                [
                    (
                        (categories_df["gaze_category"] == cat)
                        & (categories_df["block"] == n)
                    ).sum()
                    / max(1, (categories_df["block"] == n).sum())
                    for n in names
                ],
                dtype=float,
            )
            lbl = cat.replace("_", " ").title()
            ax.bar(
                x,
                props,
                bottom=bottom,
                color=CATEGORY_COLORS[cat],
                alpha=0.85,
                label=lbl,
                edgecolor="white",
                linewidth=0.5,
            )
            bottom += props
        ax.set_xticks(x)
        ax.set_xticklabels([n.capitalize() for n in names])
        ax.set(ylabel="Proportion", ylim=(0, 1))
        ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
        fig.suptitle(
            "Gaze Category Proportions by Interaction Context",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        save_figure(fig, output_path, "gaze-metrics")


def plot_gaze_convergence_per_block(
    convergence_df: pd.DataFrame, blocks: List[SessionBlock], output_path: Path
) -> None:
    """Figure 4: Gaze convergence — boxplot + per-block time series."""
    plot_block_boxplot_and_timeseries(
        convergence_df,
        blocks,
        "gaze_convergence_score",
        "Gaze convergence\n(heatmap overlap)",
        "Parent-Child Gaze Convergence",
        output_path,
        "gaze-metrics",
        ylim=(0.0, 1.0),
        rolling_s=6.0,
    )


def save_gaze_outputs(
    camera_dir: Path, results: Dict[str, Any], blocks: List[SessionBlock]
) -> None:
    """Write gaze CSVs, summary JSON, and plots, cleaning stale files when empty."""
    cdir = Path(camera_dir)
    cat_df, conv_df = results["categories_df"], results["convergence_df"]
    write_csv_or_empty(
        cat_df, cdir / "gaze_metrics_categories.csv", CATEGORIES_TABLE_COLUMNS
    )
    write_csv_or_empty(
        conv_df, cdir / "gaze_metrics_convergence.csv", CONVERGENCE_TABLE_COLUMNS
    )
    write_json(cdir / "gaze_metrics_summary.json", results["block_stats"])
    for df, stem, fn in (
        (cat_df, "gaze_categories", plot_gaze_categories_per_block),
        (conv_df, "gaze_convergence", plot_gaze_convergence_per_block),
    ):
        if not df.empty:
            fn(df, blocks, cdir / stem)
        else:
            for suf in (".png", ".svg"):
                (cdir / f"{stem}{suf}").unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    specs = [
        ("--camera-dir", str),
        ("--session-config", str),
        ("--camera-id", "camera_a", str),
        ("--gaze-csv", "gaze_heatmap.csv", str),
        ("--gaze-npz", "gaze_heatmaps.npz", str),
        ("--pose-input", "pose_3d_smooth.csv", str),
        ("--tracks-input", "tracks_2d_smooth.csv", str),
    ]
    return build_cli_parser(
        "video-gaze-metrics", "Compute per-block gaze metrics.", specs
    )


def main() -> None:
    """CLI entry point."""
    a = build_arg_parser().parse_args()
    cdir = Path(a.camera_dir)
    cfg = load_session_config(a.session_config)
    mp, blocks = cfg.get_camera_mapping(a.camera_id), cfg.blocks_for_camera(a.camera_id)
    npz = cdir / a.gaze_npz
    if npz.exists():
        data = np.load(npz)
        heatmaps, hm_keys = data["heatmaps"], list(data["keys"])
    else:
        heatmaps, hm_keys = np.array([]), []
    w, h = frame_image_size(cdir, (cfg.image_width, cfg.image_height))
    res = compute_per_block_gaze_metrics(
        pd.read_csv(cdir / a.gaze_csv),
        pd.read_csv(cdir / a.pose_input),
        pd.read_csv(cdir / a.tracks_input),
        heatmaps,
        hm_keys,
        blocks,
        mp.parent_track_id,
        mp.child_track_id,
        w,
        h,
    )
    save_gaze_outputs(cdir, res, blocks)


__all__ = [
    "BLOCK_COLORS",
    "CATEGORY_ORDER",
    "build_arg_parser",
    "compute_per_block_gaze_metrics",
    "main",
    "plot_gaze_categories_per_block",
    "plot_gaze_convergence_per_block",
    "save_gaze_outputs",
]

if __name__ == "__main__":
    main()

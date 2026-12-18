"""Visualization for parent-child synchrony metrics with session block shading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaze_analysis.config import (
    SessionBlock,
    add_time_range_args,
    filter_by_time_range,
    load_session_config,
    resolve_time_range,
)


def _ensure_ax(
    ax: Optional[plt.Axes], figsize: tuple[float, float] = (14, 3)
) -> plt.Axes:
    return ax if ax is not None else plt.subplots(1, 1, figsize=figsize)[1]


def _shade_blocks(
    ax: plt.Axes, blocks: List[SessionBlock], alpha: float = 0.15
) -> None:
    """Add vertical background shading for session blocks (omitted from legend)."""
    for b in blocks:
        ax.axvspan(b.start_s, b.end_s, alpha=alpha, color=b.color)


def plot_torso_proximity(
    proximity_df: pd.DataFrame,
    blocks: List[SessionBlock],
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot torso proximity distance over time."""
    ax = _ensure_ax(ax)
    _shade_blocks(ax, blocks)
    ax.plot(
        proximity_df["timestamp_s"],
        proximity_df["torso_distance_px"],
        linewidth=0.6,
        color="black",
        alpha=0.7,
    )
    ax.set(ylabel="Distance (px)", title="Torso Proximity", xlabel="Time (s)")
    return ax


def plot_movement_xcorr(
    xcorr_df: pd.DataFrame,
    blocks: List[SessionBlock],
    axes: Optional[tuple[plt.Axes, plt.Axes]] = None,
) -> tuple[plt.Axes, plt.Axes]:
    """Plot movement cross-correlation peak r and peak lag."""
    ax_r, ax_lag = (
        axes
        if axes is not None
        else plt.subplots(2, 1, figsize=(14, 5), sharex=True)[1]
    )
    mid = (xcorr_df["window_start_s"] + xcorr_df["window_end_s"]) / 2
    _shade_blocks(ax_r, blocks)
    ax_r.bar(mid, xcorr_df["peak_xcorr"], width=1.0, color="steelblue", alpha=0.7)
    ax_r.set(ylabel="Peak r", title="Movement Cross-Correlation", ylim=(0, 1))
    _shade_blocks(ax_lag, blocks)
    ax_lag.bar(mid, xcorr_df["peak_lag_s"], width=1.0, color="coral", alpha=0.7)
    ax_lag.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax_lag.set(
        ylabel="Lag (s)", xlabel="Time (s)", title="Peak Lag (positive = child follows)"
    )
    return ax_r, ax_lag


def plot_movement_sync(
    sync_df: pd.DataFrame,
    blocks: List[SessionBlock],
    chance: Optional[Dict[str, float]] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot whole-body movement synchrony per 20 s window with chance levels."""
    ax = _ensure_ax(ax)
    _shade_blocks(ax, blocks)
    if not sync_df.empty:
        mid = (sync_df["window_start_s"] + sync_df["window_end_s"]) / 2
        ax.bar(mid, sync_df["sync_r"], width=8.0, color="steelblue", alpha=0.7)
    else:
        ax.text(
            0.5,
            0.5,
            "No unbroken 20-second stretches with both people tracked",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    for b in blocks:
        lvl = (chance or {}).get(b.name)
        if lvl is not None and not pd.isna(lvl):
            ax.hlines(
                lvl, b.start_s, b.end_s, color="black", linestyle="--", linewidth=1.2
            )
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set(
        ylim=(-1, 1),
        ylabel="r",
        title="Movement synchrony (whole body, 20 s windows; dashed = chance)",
    )
    return ax


def plot_gaze_categories(
    gaze_cat_df: pd.DataFrame,
    blocks: List[SessionBlock],
    window_s: float = 10.0,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot rolling gaze category proportions as a gap-aware stacked area chart."""
    from gaze_analysis.gaze_categories import CATEGORIES, CATEGORY_COLORS

    ax = _ensure_ax(ax)
    _shade_blocks(ax, blocks)
    df = gaze_cat_df.sort_values("timestamp_s").reset_index(drop=True)
    ts = df["timestamp_s"].to_numpy(float)
    if len(ts) == 0:
        ax.set(
            ylabel="Proportion", title="Gaze Categories", xlabel="Time (s)", ylim=(0, 1)
        )
        return ax

    t0, t1 = float(ts[0]), float(ts[-1])
    if t1 - t0 < window_s:
        centers = np.array([t0, max(t1, t0 + 1e-3)])
        counts = df["gaze_category"].value_counts()
        props = {c: np.full(2, counts.get(c, 0) / len(df)) for c in CATEGORIES}
        has_data = np.ones(2, dtype=bool)
    else:
        step = window_s / 2
        centers = np.arange(t0 + step, t1 - step + step, step)
        props = {c: np.full(len(centers), np.nan) for c in CATEGORIES}
        has_data = np.zeros(len(centers), dtype=bool)
        for i, tc in enumerate(centers):
            m = (ts >= tc - step) & (ts < tc + step)
            n_in = int(m.sum())
            if n_in == 0:
                continue
            has_data[i] = True
            counts = df.loc[m, "gaze_category"].value_counts()
            for c in CATEGORIES:
                props[c][i] = counts.get(c, 0) / n_in

    bottom = np.zeros(len(centers))
    for c in CATEGORIES:
        top = bottom + np.where(has_data, props[c], 0.0)
        ax.fill_between(
            centers,
            np.where(has_data, bottom, np.nan),
            np.where(has_data, top, np.nan),
            alpha=0.8,
            color=CATEGORY_COLORS[c],
            label=c.replace("_", " "),
        )
        bottom = top
    ax.set(ylabel="Proportion", title="Gaze Categories", xlabel="Time (s)", ylim=(0, 1))
    ax.legend(loc="upper right", fontsize=7)
    return ax


def plot_gaze_convergence(
    convergence_df: pd.DataFrame,
    blocks: List[SessionBlock],
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot gaze convergence (heatmap overlap) over time."""
    ax = _ensure_ax(ax)
    _shade_blocks(ax, blocks)
    ax.plot(
        convergence_df["timestamp_s"],
        convergence_df["gaze_convergence_score"],
        linewidth=0.6,
        color="purple",
        alpha=0.7,
    )
    ax.set(
        ylabel="Heatmap Overlap",
        title="Gaze Convergence",
        xlabel="Time (s)",
        ylim=(0, 1),
    )
    return ax


def plot_dashboard(
    proximity_df: pd.DataFrame,
    xcorr_df: pd.DataFrame,
    gaze_cat_df: pd.DataFrame,
    convergence_df: pd.DataFrame,
    blocks: List[SessionBlock],
    title: str = "Parent-Child Synchrony Dashboard",
    sync_df: Optional[pd.DataFrame] = None,
    sync_chance: Optional[Dict[str, float]] = None,
) -> plt.Figure:
    """Create the multi-panel parent-child synchrony dashboard."""
    from matplotlib.patches import Patch

    use_sync = sync_df is not None
    n_rows = 4 if use_sync else 5
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 3.6 * n_rows), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

    plot_torso_proximity(proximity_df, blocks, ax=axes[0])
    if use_sync:
        plot_movement_sync(sync_df, blocks, chance=sync_chance, ax=axes[1])
    else:
        plot_movement_xcorr(xcorr_df, blocks, axes=(axes[1], axes[2]))
    plot_gaze_categories(gaze_cat_df, blocks, ax=axes[n_rows - 2])

    last = axes[n_rows - 1]
    if not convergence_df.empty:
        plot_gaze_convergence(convergence_df, blocks, ax=last)
    else:
        last.text(
            0.5,
            0.5,
            "No gaze convergence data",
            ha="center",
            va="center",
            transform=last.transAxes,
        )
        last.set_title("Gaze Convergence")

    if blocks:
        handles = [
            Patch(facecolor=b.color, alpha=0.3, label=b.name.replace("_", " "))
            for b in blocks
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=max(1, len(handles)), fontsize=9
        )
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    return fig


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for gaze-plot."""
    p = argparse.ArgumentParser(
        prog="gaze-plot", description="Plot parent-child synchrony metrics."
    )
    p.add_argument("--camera-dir", required=True, type=str)
    p.add_argument("--session-config", required=True, type=str)
    p.add_argument("--camera-id", default="camera_a", type=str)
    p.add_argument("--metrics-csv", default="synchrony_metrics.csv", type=str)
    p.add_argument("--xcorr-csv", default="", type=str)
    p.add_argument("--output", default="synchrony_dashboard.png", type=str)
    add_time_range_args(p)
    return p


def main() -> None:
    """CLI entry point for gaze-plot."""
    args = build_arg_parser().parse_args()
    cam_dir = Path(args.camera_dir)
    cfg = load_session_config(args.session_config)
    blocks = cfg.blocks_for_camera(args.camera_id)
    t0, t1 = resolve_time_range(
        cfg, args.start_s, args.end_s, args.time_block, camera_id=args.camera_id
    )

    df = filter_by_time_range(pd.read_csv(cam_dir / args.metrics_csv), t0, t1)
    prox = df[["frame_idx", "timestamp_s", "torso_distance_px"]].dropna(
        subset=["torso_distance_px"]
    )
    xcorr_p = cam_dir / (args.xcorr_csv or "movement_xcorr.csv")
    xcorr = (
        filter_by_time_range(pd.read_csv(xcorr_p), t0, t1, "window_start_s")
        if xcorr_p.exists()
        else pd.DataFrame(
            columns=["window_start_s", "window_end_s", "peak_xcorr", "peak_lag_s"]
        )
    )
    sync_df, sync_chance = None, {}
    if (cam_dir / "pose_metrics_sync.csv").exists():
        sync_df = filter_by_time_range(
            pd.read_csv(cam_dir / "pose_metrics_sync.csv"), t0, t1, "window_start_s"
        )
        if (cam_dir / "pose_metrics_summary.json").exists():
            sync_chance = {
                s["block"]: s["sync_chance_mean"]
                for s in json.loads(
                    (cam_dir / "pose_metrics_summary.json").read_text(encoding="utf-8")
                )
                if s.get("sync_chance_mean") is not None
            }
    gaze_cat = df[["frame_idx", "timestamp_s", "gaze_category"]].dropna(
        subset=["gaze_category"]
    )
    conv = (
        df[["frame_idx", "timestamp_s", "gaze_convergence_score"]].dropna(
            subset=["gaze_convergence_score"]
        )
        if "gaze_convergence_score" in df.columns
        else pd.DataFrame(
            columns=["frame_idx", "timestamp_s", "gaze_convergence_score"]
        )
    )
    fig = plot_dashboard(
        prox,
        xcorr,
        gaze_cat,
        conv,
        blocks,
        title=f"Synchrony: {cfg.session_id} / {args.camera_id}",
        sync_df=sync_df,
        sync_chance=sync_chance,
    )
    out = cam_dir / args.output
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Dashboard saved to {out}")


if __name__ == "__main__":
    main()

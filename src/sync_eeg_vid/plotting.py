"""Plotting and visualization for EEG synchronization data."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .eeg_io import DEFAULT_IR_COLUMN, NUM_EEG_CHANNELS, _load_raw_eeg, _read_eeg_header
from .util import _validate_file_exists

Marker = Tuple[float, str, int, str]


def _add_stream(
    ax: Any, y: int, dur: float, color: str, label: str, markers: Sequence[Marker]
) -> None:
    """Plot a horizontal stream bar with event markers."""
    ax.barh(y, max(0.0, dur), left=0, height=0.4, color=color, alpha=0.7, label=label)
    for x, fmt, sz, lbl in markers:
        ax.plot(x, y, fmt, markersize=sz, label=lbl)


def _add_sync_arrow(
    ax: Any,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: str,
    text: str,
    rad: float = 0.0,
) -> None:
    """Draw a bidirectional sync arrow and boxed offset label."""
    ap: Dict[str, Any] = {"arrowstyle": "<->", "color": color, "lw": 2}
    if rad:
        ap["connectionstyle"] = f"arc3,rad={rad}"
    ax.annotate("", xy=p1, xytext=p2, arrowprops=ap)
    box = {"boxstyle": "round", "facecolor": "white", "alpha": 0.9}
    mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    ax.text(mx, my, text, ha="center", va="center", fontsize=9, bbox=box)


def plot_sync_timeline(
    eeg_sync_result: Dict[str, Any],
    video_sync_result: Optional[Dict[str, Any]] = None,
    eeg_eeg_sync_result: Optional[Dict[str, Any]] = None,
    figsize: Tuple[int, int] = (14, 8),
):
    """Visualize synchronization timeline across EEG and video streams."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    dual, has_vb = eeg_eeg_sync_result is not None, video_sync_result is not None
    ca = (video_sync_result or {}).get("claps_a") or []
    cb = (video_sync_result or {}).get("claps_b") or []
    yticks: List[int] = []
    ylabels: List[str] = []

    def _track(dur: float, col: str, name: str, ms: Sequence[Marker]) -> int:
        y = len(yticks)
        _add_stream(ax, y, dur, col, name, ms)
        yticks.append(y)
        ylabels.append(name)
        return y

    vb_y = -1
    if has_vb:
        max_b = max((c["timestamp"] for c in cb), default=0.0)
        mb = [
            (c["timestamp"], "g^", 8, "" if i else "Clap 1 (Video B)")
            for i, c in enumerate(cb)
        ]
        vb_y = _track(max_b, "#9b59b6", "Video B", mb)

    va_t = float(eeg_sync_result["video_sync_time"])
    va_end = max([va_t] + [c["timestamp"] for c in ca])
    ma = [(va_t, "r*", 12, "Red Light (Video A)")] + [
        (c["timestamp"], "g^", 8, "" if i else "Clap 1 (Video A)")
        for i, c in enumerate(ca)
    ]
    va_y = _track(va_end, "#e74c3c", "Video A", ma)

    eb_y = -1
    if dual:
        eb_t = float(eeg_eeg_sync_result["eeg_sync_time_b"])
        eb_y = _track(eb_t, "#2ecc71", "EEG B", [(eb_t, "ro", 8, "IR Pulse (EEG B)")])

    ea_t = float(eeg_sync_result["eeg_sync_time"])
    ename = "EEG A" if dual else "EEG"
    iname = "IR Pulse (EEG A)" if dual else "IR Pulse"
    ea_y = _track(ea_t, "#3498db", ename, [(ea_t, "ro", 8, iname)])

    if dual:
        ta, tb = float(eeg_eeg_sync_result["eeg_sync_time_a"]), float(
            eeg_eeg_sync_result["eeg_sync_time_b"]
        )
        txt = f"d={eeg_eeg_sync_result['offset']:.3f}s"
        _add_sync_arrow(ax, (ta, ea_y - 0.25), (tb, eb_y + 0.25), "purple", txt)

    ev_txt = f"d={eeg_sync_result['offset']:.3f}s"
    _add_sync_arrow(
        ax,
        (va_t, va_y + 0.25),
        (ea_t, ea_y - 0.25),
        "green",
        ev_txt,
        0.15 if dual else 0.0,
    )

    if has_vb:
        vo, std = float(video_sync_result["offset"]), float(
            video_sync_result.get("offset_std", 0.0)
        )
        ta = (
            ca[0]["timestamp"]
            if (ca and cb)
            else float(video_sync_result.get("sync_time_a", va_t))
        )
        tb = (
            cb[0]["timestamp"]
            if (ca and cb)
            else float(video_sync_result.get("sync_time_b", 0.0))
        )
        lbl = f"d={vo:.3f}s\n+-{std * 1000:.0f}ms" if std > 0 else f"d={vo:.3f}s"
        _add_sync_arrow(ax, (ta, va_y - 0.25), (tb, vb_y + 0.25), "orange", lbl)

    parts = (["Dual EEG"] if dual else []) + (["Dual Video"] if has_vb else [])
    title = (
        " + ".join(parts) + " Synchronization" if parts else "EEG-Video Synchronization"
    )
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def plot_eeg_data(
    eeg_filepath: Union[str, Path],
    start_time: float = 0,
    duration: float = 10,
    channels: Optional[List[int]] = None,
    sync_time: Optional[float] = None,
    show_ir: bool = True,
):
    """Plot a streamed time slice of EEG channels and optional IR channel."""
    import matplotlib.pyplot as plt

    if start_time < 0 or duration <= 0:
        raise ValueError(
            f"Expected start_time>=0 and duration>0, got {start_time}, {duration}"
        )
    path = _validate_file_exists(eeg_filepath)
    ch_idx = list(range(NUM_EEG_CHANNELS)) if channels is None else list(channels)
    specs = [(f"EXG Channel {i}", f"Ch {i}", None, 0.5) for i in ch_idx]
    if show_ir:
        specs.append((DEFAULT_IR_COLUMN, "IR Blaster", "orange", 1.0))
    if not specs:
        raise ValueError("Select at least one EEG channel or enable show_ir=True.")

    sr, _, _ = _read_eeg_header(path)
    s0 = int(start_time * sr)
    seg, _ = _load_raw_eeg(path, skiprows_extra=s0, nrows=max(1, int(duration * sr)))
    t_ax = (s0 + np.arange(len(seg))) / sr

    fig, axes = plt.subplots(len(specs), 1, figsize=(14, 2 * len(specs)), sharex=True)
    ax_list = [axes] if len(specs) == 1 else list(axes)
    in_win = sync_time is not None and start_time <= sync_time <= start_time + duration

    for i, (col, ylab, color, lw) in enumerate(specs):
        if col in seg.columns:
            kw = {"linewidth": lw, **({"color": color} if color else {})}
            ax_list[i].plot(t_ax, pd.to_numeric(seg[col], errors="coerce"), **kw)
            ax_list[i].set_ylabel(ylab, fontsize=10)
            ax_list[i].grid(alpha=0.3)
            if in_win:
                ax_list[i].axvline(
                    sync_time, color="red", ls="--", alpha=0.7, label="Sync Point"
                )
                if i == 0:
                    ax_list[i].legend(loc="upper right")

    ax_list[-1].set_xlabel("Time (seconds)", fontsize=12)
    fig.suptitle(
        f"EEG Data: {start_time}s to {start_time + duration}s",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig

"""High-level synchronization pipelines for EEG and video data."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from .eeg_io import find_sync_pulse
from .util import ask_yes_no
from .viewer import VideoFrameViewer


def _detect_ir_pulse(filepath: Union[str, Path], label: str) -> Optional[float]:
    """Find IR pulse in ``filepath`` and log progress; return ``None`` on failure."""
    print(f"\nAnalyzing {label} for IR blaster pulse...")
    try:
        sync_time, source = find_sync_pulse(filepath)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error in {label}: {exc}")
        return None
    print(f"  Using: {source} | IR pulse at {sync_time:.4f}s in {label}")
    return sync_time


def _mark_video_claps(
    video_path: Union[str, Path],
    window_name: str,
    approx_time: Optional[Union[str, float]] = None,
    expected_count: Optional[int] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Open viewer to mark claps, returning them sorted chronologically."""
    try:
        with VideoFrameViewer(video_path) as viewer:
            claps = viewer.find_multiple_frames(
                window_name, approx_time, expected_count
            )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}")
        return None
    return sorted(claps, key=lambda c: c["timestamp"]) if claps else None


def sync_two_eeg_files(
    eeg_filepath_a: Union[str, Path], eeg_filepath_b: Union[str, Path]
) -> Optional[Dict[str, Any]]:
    """Synchronize two EEG recordings via IR pulses (``time_a = time_b + offset``)."""
    print("=" * 60 + "\nSynchronizing Two EEG Recordings\n" + "=" * 60)
    sync_a = _detect_ir_pulse(eeg_filepath_a, "EEG file A")
    sync_b = (
        _detect_ir_pulse(eeg_filepath_b, "EEG file B") if sync_a is not None else None
    )
    if sync_a is None or sync_b is None:
        return None

    offset = sync_a - sync_b
    print(f"\nEEG sync complete! Offset (A - B): {offset:.4f}s")
    return {
        "eeg_file_a": str(eeg_filepath_a),
        "eeg_file_b": str(eeg_filepath_b),
        "eeg_sync_time_a": sync_a,
        "eeg_sync_time_b": sync_b,
        "offset": offset,
        "note": f"To convert EEG B time to EEG A time: time_a = time_b + {offset:.4f}",
    }


def sync_eeg_to_video(
    eeg_filepath: Union[str, Path],
    video_path: Union[str, Path],
    approx_video_time: Optional[Union[str, float]] = None,
) -> Optional[Dict[str, Any]]:
    """Synchronize EEG to video via IR pulse and red light (``video_time = eeg_time + offset``)."""
    print("=" * 60 + "\nSynchronizing EEG to Video\n" + "=" * 60)
    eeg_sync_time = _detect_ir_pulse(eeg_filepath, "EEG data")
    if eeg_sync_time is None:
        return None
    try:
        with VideoFrameViewer(video_path) as viewer:
            res = viewer.find_frame("Find RED LIGHT sync", approx_video_time)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}")
        return None
    if not res or not res.get("marked"):
        print("Synchronization cancelled")
        return None

    video_sync_time = float(res["timestamp"])
    offset = video_sync_time - eeg_sync_time
    print(
        f"\nEEG-Video sync complete! Offset: {offset:.4f}s (frame {res['frame_number']})"
    )
    return {
        "eeg_file": str(eeg_filepath),
        "video_file": str(video_path),
        "eeg_sync_time": eeg_sync_time,
        "video_sync_time": video_sync_time,
        "video_frame": res["frame_number"],
        "offset": offset,
        "note": f"To convert EEG time to video time: video_time = eeg_time + {offset:.4f}",
    }


def sync_videos(
    video_a_path: Union[str, Path],
    video_b_path: Union[str, Path],
    approx_time_a: Optional[Union[str, float]] = None,
    approx_time_b: Optional[Union[str, float]] = None,
) -> Optional[Dict[str, Any]]:
    """Synchronize two videos via multi-clap marking (``time_a = time_b + offset``)."""
    print(
        "\n" + "=" * 60 + "\nSynchronizing Video B to Video A (Multi-Clap)\n" + "=" * 60
    )
    claps_a = _mark_video_claps(video_a_path, "Mark CLAPS in Video A", approx_time_a)
    if not claps_a:
        print("Synchronization cancelled (no claps marked in Video A)")
        return None

    num_claps, claps_b, max_attempts = len(claps_a), None, 3
    for attempt in range(max_attempts):
        claps_b = _mark_video_claps(
            video_b_path, "Mark CLAPS in Video B", approx_time_b, num_claps
        )
        if not claps_b:
            print("Synchronization cancelled (no claps marked in Video B)")
            return None
        if len(claps_b) == num_claps:
            break
        print(f"\nMismatch: Video A has {num_claps} claps, Video B has {len(claps_b)}.")
        if attempt < max_attempts - 1 and ask_yes_no("  Re-mark claps in Video B?"):
            continue
        break

    assert claps_b is not None
    n = min(num_claps, len(claps_b))
    ta = np.array([c["timestamp"] for c in claps_a[:n]], dtype=float)
    tb = np.array([c["timestamp"] for c in claps_b[:n]], dtype=float)
    offsets = (ta - tb).tolist()
    avg_offset = float(np.mean(offsets))
    offset_std = float(np.std(offsets, ddof=1)) if n > 1 else 0.0

    scale, drift_ppm = 1.0, 0.0
    residuals = [float(o - avg_offset) for o in offsets]
    if n >= 2 and float(tb[-1] - tb[0]) > 1e-6:
        slope, intercept = np.polyfit(tb, ta, 1)
        scale, drift_ppm = float(slope), float((slope - 1.0) * 1e6)
        residuals = [float(r) for r in (ta - (scale * tb + intercept))]

    print(f"  Mean offset: {avg_offset:.4f}s (sd={offset_std:.4f}s)")
    if n >= 2:
        max_res = max(abs(r) for r in residuals) * 1000
        print(f"  Clock drift: {drift_ppm:+.1f} ppm | max residual: {max_res:.1f} ms")
        if offset_std > 0.1:
            print("  Warning: High variability in offsets (>0.1s)")

    return {
        "video_a": str(video_a_path),
        "video_b": str(video_b_path),
        "claps_a": claps_a,
        "claps_b": claps_b,
        "offsets": offsets,
        "offset": avg_offset,
        "offset_std": offset_std,
        "scale": scale,
        "drift_ppm": drift_ppm,
        "residuals": residuals,
        "note": f"To convert Video B time to Video A time: time_a = time_b + {avg_offset:.4f}",
    }

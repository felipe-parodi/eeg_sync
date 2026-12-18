"""EEG-video synchronization using OpenBCI IR pulses and visual/audio cues."""

from .cli import main, validate_file_paths
from .eeg_io import (
    extract_eeg_segment,
    find_sync_from_csv,
    find_sync_from_raw_eeg,
    find_sync_pulse,
)
from .plotting import plot_eeg_data, plot_sync_timeline
from .sync_pipeline import sync_eeg_to_video, sync_two_eeg_files, sync_videos
from .viewer import VideoFrameViewer

__all__ = [
    "VideoFrameViewer",
    "extract_eeg_segment",
    "find_sync_from_csv",
    "find_sync_from_raw_eeg",
    "find_sync_pulse",
    "main",
    "plot_eeg_data",
    "plot_sync_timeline",
    "sync_eeg_to_video",
    "sync_two_eeg_files",
    "sync_videos",
    "validate_file_paths",
]

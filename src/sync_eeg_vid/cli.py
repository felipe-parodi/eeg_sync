"""Command-line interface for EEG-video synchronization."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .plotting import plot_sync_timeline
from .sync_pipeline import sync_eeg_to_video, sync_two_eeg_files, sync_videos
from .util import ask_file_path, ask_yes_no, parse_timestamp

EEG_EXTS = frozenset({".csv", ".txt"})
VIDEO_EXTS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".m4v"})


def _banner(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def _ask_timestamp_hint(label: str) -> Optional[str]:
    """Prompt for an optional timestamp hint, re-prompting on invalid input."""
    while True:
        raw = input(f"{label} (ENTER for 0:00): ").strip()
        if not raw:
            return None
        try:
            parse_timestamp(raw)
            return raw
        except ValueError as exc:
            print(f"  Invalid timestamp ({exc}). Use 'H:MM:SS', 'M:SS', or seconds.")


def _confirm_output_path(default_name: str) -> Optional[Path]:
    """Return output Path, prompting before overwriting an existing file."""
    path = Path(default_name)
    while path.exists():
        if ask_yes_no(f"'{path}' already exists. Overwrite it?"):
            return path
        alt = input("Enter another filename (or ENTER to skip saving): ").strip()
        if not alt:
            return None
        path = Path(alt)
    return path


def collect_all_files() -> Dict[str, Optional[str]]:
    """Collect required and optional EEG/video file paths upfront."""
    _banner("FILE SELECTION")
    print("Required: 1 EEG (.csv/.txt) + 1 Video (.mp4/.mov/.avi/.mkv/.m4v)")
    return {
        "eeg_file_a": ask_file_path("EEG File A (.csv/.txt) - REQUIRED"),
        "eeg_file_b": ask_file_path("EEG File B (.csv/.txt) - OPTIONAL", optional=True),
        "video_a": ask_file_path("Video A (red light sync) - REQUIRED"),
        "video_b": ask_file_path("Video B - OPTIONAL", optional=True),
    }


def validate_file_paths(files: Dict[str, Optional[str]]) -> Tuple[bool, List[str]]:
    """Validate required fields, normalized duplicate paths, and extensions."""
    errors: List[str] = []
    if not files.get("eeg_file_a"):
        errors.append("At least one EEG file is required")
    if not files.get("video_a"):
        errors.append("At least one Video file is required")

    seen: Dict[str, str] = {}
    for key, filepath in files.items():
        if not filepath:
            continue
        norm = os.path.normcase(os.path.abspath(filepath))
        if norm in seen:
            errors.append(f"Duplicate file: {seen[norm]} and {key} are the same file")
        else:
            seen[norm] = key
        suf = Path(filepath).suffix.lower()
        if "eeg" in key.lower() and suf not in EEG_EXTS:
            errors.append(f"{key}: Expected EEG file (.csv/.txt), got {suf}")
        elif "video" in key.lower() and suf not in VIDEO_EXTS:
            errors.append(f"{key}: Expected video file, got {suf}")
    return len(errors) == 0, errors


def determine_workflow(files: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Determine which sync stages will run based on provided files."""
    steps: List[str] = []
    s_ee = bool(files.get("eeg_file_a") and files.get("eeg_file_b"))
    s_ev = bool(
        (files.get("eeg_file_a") or files.get("eeg_file_b")) and files.get("video_a")
    )
    s_vv = bool(files.get("video_a") and files.get("video_b"))
    if s_ee:
        steps.append(f"Step {len(steps) + 1}: Sync EEG A <-> EEG B")
    if s_ev:
        lbl = "EEG A" if files.get("eeg_file_a") else "EEG B"
        steps.append(f"Step {len(steps) + 1}: Sync {lbl} -> Video A")
    if s_vv:
        steps.append(f"Step {len(steps) + 1}: Sync Video A <-> Video B")
    return {
        "sync_eeg_to_eeg": s_ee,
        "sync_eeg_to_video": s_ev,
        "sync_video_to_video": s_vv,
        "steps": steps,
    }


def ask_red_light_timestamp() -> Optional[str]:
    """Prompt for validated red-light timestamp hint in Video A."""
    _banner("RED LIGHT TIMESTAMP HINT")
    return _ask_timestamp_hint("Approximate time of RED LIGHT in Video A")


def ask_clap_timestamps() -> Tuple[Optional[str], Optional[str]]:
    """Prompt for validated clap timestamp hints in Videos A and B."""
    _banner("CLAP TIMESTAMP HINTS")
    return (
        _ask_timestamp_hint("Approximate time of CLAPS in Video A"),
        _ask_timestamp_hint("Approximate time of CLAPS in Video B"),
    )


def main() -> None:
    """Main interactive CLI for EEG-video synchronization."""
    _banner("EEG-VIDEO SYNCHRONIZATION TOOL")
    files = collect_all_files()
    ok, errors = validate_file_paths(files)
    if not ok:
        print("Validation errors:\n" + "\n".join(f"  - {e}" for e in errors))
        return

    wf = determine_workflow(files)
    _banner("WORKFLOW PREVIEW")
    print("\n".join(f"  {s}" for s in wf["steps"]))
    if not ask_yes_no("\nProceed with synchronization?"):
        print("Cancelled.")
        return

    eeg_eeg = eeg_vid = vid_vid = None
    eeg_ref = files.get("eeg_file_a") or files.get("eeg_file_b")
    if wf["sync_eeg_to_eeg"]:
        eeg_eeg = sync_two_eeg_files(files["eeg_file_a"], files["eeg_file_b"])
        if eeg_eeg is None:
            return
    if wf["sync_eeg_to_video"]:
        eeg_vid = sync_eeg_to_video(
            eeg_ref, files["video_a"], ask_red_light_timestamp()
        )
        if eeg_vid is None:
            return
    if wf["sync_video_to_video"]:
        a_hint, b_hint = ask_clap_timestamps()
        vid_vid = sync_videos(files["video_a"], files["video_b"], a_hint, b_hint)

    _banner("SYNCHRONIZATION SUMMARY")
    for title, res in (
        ("EEG A <-> B", eeg_eeg),
        ("EEG <-> Video A", eeg_vid),
        ("Video A <-> B", vid_vid),
    ):
        if res:
            print(f"\n{title}: offset={res['offset']:.4f}s\n  {res['note']}")

    if ask_yes_no("\nSave synchronization results to file?"):
        out = _confirm_output_path("sync_results.json")
        if out is not None:
            payload = {
                "eeg_a_to_eeg_b": eeg_eeg,
                "eeg_to_video_a": eeg_vid,
                "video_a_to_video_b": vid_vid,
            }
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Results saved to {out}")

    if eeg_vid and ask_yes_no("\nGenerate synchronization timeline plot?"):
        plot_path = _confirm_output_path("sync_timeline.png")
        if plot_path is not None:
            try:
                import matplotlib.pyplot as plt

                fig = plot_sync_timeline(eeg_vid, vid_vid, eeg_eeg)
                fig.savefig(plot_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"Plot saved to {plot_path}")
            except Exception as exc:
                print(f"Could not generate plot: {exc}")
    print("\nDone!")


if __name__ == "__main__":
    main()

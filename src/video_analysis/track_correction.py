"""Apply track ID corrections to tracks and pose CSVs.

Reads a ``track_corrections.json`` produced by the interactive annotator
and rewrites ``tracks_2d.csv`` and ``pose_3d.csv`` with corrected IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd


def load_corrections(path: Path) -> Dict[int, Dict[int, int]]:
    """Load corrections JSON.

    Args:
        path: Path to ``track_corrections.json``.

    Returns:
        Dict mapping ``frame_idx`` → ``{old_track_id: new_track_id}``.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Corrections file not found: {path}")
    with open(path) as f:
        raw = json.load(f)
    return {int(k): {int(ok): int(nv) for ok, nv in v.items()} for k, v in raw.items()}


def apply_corrections(
    df: pd.DataFrame,
    corrections: Dict[int, Dict[int, int]],
    id_column: str = "track_id",
) -> pd.DataFrame:
    """Apply track ID remapping to a DataFrame in one vectorized pass.

    For each frame in *corrections*, the ``id_column`` values are remapped
    according to the old→new mapping. ID swaps are handled atomically
    per frame (all remaps applied simultaneously). When a ``track_label``
    column is present, reassigned rows have their ``track_label`` updated
    to stay in sync with the new track ID.

    Args:
        df: DataFrame with ``frame_idx`` and *id_column* columns.
        corrections: ``{frame_idx: {old_id: new_id}}`` mapping.
        id_column: Name of the column containing track IDs.

    Returns:
        New DataFrame with corrected IDs (and synced ``track_label``).
    """
    df = df.copy()
    if df.empty or not corrections:
        return df

    pair_map: Dict[Tuple[int, int], int] = {
        (int(frame_idx), int(old_id)): int(new_id)
        for frame_idx, remap in corrections.items()
        for old_id, new_id in remap.items()
    }
    if not pair_map:
        return df

    old_ids = df[id_column].astype(int)
    keys = pd.MultiIndex.from_arrays([df["frame_idx"].astype(int), old_ids])
    mapped = keys.map(pair_map)
    changed = pd.notna(mapped)
    if not changed.any():
        return df

    # Build canonical track_id -> track_label mapping BEFORE mutating track_id.
    id_to_label: Dict[int, str] = {}
    uses_role_labels = False
    if "track_label" in df.columns:
        non_null_labels = df["track_label"].dropna().astype(str)
        uses_role_labels = bool(set(non_null_labels) & {"parent", "child"})
        for tid, grp in df.groupby(old_ids, sort=False):
            mode = grp["track_label"].dropna().astype(str).mode()
            if not mode.empty:
                id_to_label[int(tid)] = str(mode.iloc[0])

    new_ids = old_ids.to_numpy().copy()
    new_ids[changed] = mapped[changed].astype(int).to_numpy()
    df[id_column] = new_ids

    if "track_label" in df.columns:

        def _label_for(tid: int) -> str:
            if tid in id_to_label:
                return id_to_label[tid]
            if uses_role_labels:
                if tid == 0:
                    return "parent"
                if tid == 1:
                    return "child"
            return f"person_{tid:02d}"

        df.loc[changed, "track_label"] = (
            pd.Series(new_ids[changed]).map(_label_for).to_numpy()
        )

    return df


def apply_corrections_to_session(
    camera_dir: Path,
    corrections_path: Path,
    tracks_input: str = "tracks_2d.csv",
    pose_input: str = "pose_3d.csv",
    tracks_output: str = "tracks_2d_corrected.csv",
    pose_output: str = "pose_3d_corrected.csv",
) -> Dict[str, Any]:
    """Apply corrections to tracks and pose CSVs in a session.

    Args:
        camera_dir: Path to the camera directory.
        corrections_path: Path to ``track_corrections.json``.
        tracks_input: Input tracks CSV filename.
        pose_input: Input pose CSV filename.
        tracks_output: Output tracks CSV filename.
        pose_output: Output pose CSV filename.

    Returns:
        Summary dict with file paths and correction counts.
    """
    corrections = load_corrections(corrections_path)
    n_frames = len(corrections)
    n_remaps = sum(len(v) for v in corrections.values())
    print(f"[track-correction] loaded {n_remaps} remaps across {n_frames} frames")

    tracks_path = camera_dir / tracks_input
    pose_path = camera_dir / pose_input

    if not tracks_path.exists() and not pose_path.exists():
        raise FileNotFoundError(
            f"Neither '{tracks_input}' nor '{pose_input}' found in "
            f"{camera_dir}. Check --session-dir / --camera, or pass "
            "--tracks-input / --pose-input if your files are named differently."
        )

    summary: Dict[str, Any] = {
        "corrections_file": str(corrections_path),
        "n_corrected_frames": n_frames,
        "n_remaps": n_remaps,
    }

    if tracks_path.exists():
        tracks_df = pd.read_csv(tracks_path)
        tracks_df = apply_corrections(tracks_df, corrections)
        out_path = camera_dir / tracks_output
        tracks_df.to_csv(out_path, index=False)
        summary["tracks_output"] = str(out_path)
        print(f"[track-correction] wrote {out_path}")
    else:
        print(f"[track-correction] skipped tracks: '{tracks_input}' not found")

    if pose_path.exists():
        pose_df = pd.read_csv(pose_path)
        pose_df = apply_corrections(pose_df, corrections)
        out_path = camera_dir / pose_output
        pose_df.to_csv(out_path, index=False)
        summary["pose_output"] = str(out_path)
        print(f"[track-correction] wrote {out_path}")
    else:
        print(f"[track-correction] skipped pose: '{pose_input}' not found")

    return summary


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="video-correct-tracks",
        description="Apply track ID corrections from annotator JSON.",
    )
    parser.add_argument("--session-dir", required=True, type=str)
    parser.add_argument("--camera", default="camera_a", type=str)
    parser.add_argument(
        "--corrections",
        default="track_corrections.json",
        type=str,
        help="Corrections JSON filename",
    )
    parser.add_argument("--tracks-input", default="tracks_2d.csv", type=str)
    parser.add_argument("--pose-input", default="pose_3d.csv", type=str)
    parser.add_argument("--tracks-output", default="tracks_2d_corrected.csv", type=str)
    parser.add_argument("--pose-output", default="pose_3d_corrected.csv", type=str)
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    session_dir = Path(args.session_dir)
    camera_dir = session_dir / args.camera
    corrections_path = camera_dir / args.corrections
    summary = apply_corrections_to_session(
        camera_dir=camera_dir,
        corrections_path=corrections_path,
        tracks_input=args.tracks_input,
        pose_input=args.pose_input,
        tracks_output=args.tracks_output,
        pose_output=args.pose_output,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

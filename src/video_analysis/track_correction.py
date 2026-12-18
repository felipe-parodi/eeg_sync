"""Apply track ID corrections from ``track_corrections.json`` to tracks and pose CSVs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from video_analysis._common import build_cli_parser

_ROLE_LABELS = {0: "parent", 1: "child"}


def load_corrections(path: Path) -> Dict[int, Dict[int, int]]:
    """Load ``{frame_idx: {old_track_id: new_track_id}}`` from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Corrections file not found: {path}")
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(k): {int(ok): int(nv) for ok, nv in v.items()} for k, v in raw.items()}


def apply_corrections(
    df: pd.DataFrame,
    corrections: Dict[int, Dict[int, int]],
    id_column: str = "track_id",
) -> pd.DataFrame:
    """Apply atomic per-frame track ID remapping and keep ``track_label`` consistent."""
    out = df.copy()
    if out.empty or not corrections:
        return out
    flat = {
        (int(f), int(o)): int(n) for f, r in corrections.items() for o, n in r.items()
    }
    frames = out["frame_idx"].to_numpy(dtype=int)
    old_ids = out[id_column].to_numpy(dtype=int)
    new_ids = [flat.get((f, tid), tid) for f, tid in zip(frames, old_ids)]
    out[id_column] = new_ids
    if "track_label" in out.columns:
        orig = out["track_label"].astype(str).tolist()
        uses_roles = any(lbl in ("parent", "child") for lbl in orig)
        flbl = {(f, tid): lbl for f, tid, lbl in zip(frames, old_ids, orig)}
        labels = []
        for f, old_id, new_id, lbl in zip(frames, old_ids, new_ids, orig):
            if new_id == old_id:
                labels.append(lbl)
            elif (uses_roles or lbl in ("parent", "child")) and new_id in _ROLE_LABELS:
                labels.append(_ROLE_LABELS[new_id])
            else:
                fb = f"person_{new_id:02d}" if lbl.startswith("person_") else lbl
                labels.append(flbl.get((f, new_id), fb))
        out["track_label"] = labels
    return out


def apply_corrections_to_session(
    camera_dir: Path,
    corrections_path: Path,
    tracks_input: str = "tracks_2d.csv",
    pose_input: str = "pose_3d.csv",
    tracks_output: str = "tracks_2d_corrected.csv",
    pose_output: str = "pose_3d_corrected.csv",
) -> Dict[str, Any]:
    """Apply corrections to tracks and/or pose CSVs in a camera directory."""
    corrections = load_corrections(corrections_path)
    targets = [
        ("tracks", tracks_input, tracks_output),
        ("pose", pose_input, pose_output),
    ]
    if not any((camera_dir / inp).exists() for _, inp, _ in targets):
        raise FileNotFoundError(
            f"Neither '{tracks_input}' nor '{pose_input}' found in {camera_dir}."
        )
    summary: Dict[str, Any] = {
        "corrections_file": str(corrections_path),
        "n_corrected_frames": len(corrections),
        "n_remaps": sum(len(v) for v in corrections.values()),
    }
    for kind, inp_name, out_name in targets:
        inp_path = camera_dir / inp_name
        if inp_path.exists():
            out_path = camera_dir / out_name
            res = apply_corrections(pd.read_csv(inp_path), corrections)
            res.to_csv(out_path, index=False)
            summary[f"{kind}_output"] = str(out_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    specs = [
        ("--session-dir", str),
        ("--camera", "camera_a", str),
        ("--corrections", "track_corrections.json", str),
        ("--tracks-input", "tracks_2d.csv", str),
        ("--pose-input", "pose_3d.csv", str),
        ("--tracks-output", "tracks_2d_corrected.csv", str),
        ("--pose-output", "pose_3d_corrected.csv", str),
    ]
    return build_cli_parser(
        "video-correct-tracks", "Apply track ID corrections.", specs
    )


def main() -> None:
    """CLI entry point."""
    a = build_arg_parser().parse_args()
    cam = Path(a.session_dir) / a.camera
    summary = apply_corrections_to_session(
        cam,
        cam / a.corrections,
        a.tracks_input,
        a.pose_input,
        a.tracks_output,
        a.pose_output,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

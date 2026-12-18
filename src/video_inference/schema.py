"""Schema contract and validators for video inference outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

REQUIRED_MANIFEST_KEYS = {
    "schema_version",
    "session_id",
    "source_videos",
    "assumptions",
    "outputs",
}
REQUIRED_TRACK_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "track_id",
    "track_label",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "track_confidence",
]
REQUIRED_POSE_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "track_id",
    "track_label",
    "keypoint_name",
    "x_m",
    "y_m",
    "z_m",
    "keypoint_confidence",
]


@dataclass
class ValidationResult:
    """Container for schema validation results."""

    is_valid: bool
    errors: List[str]


def _to_numeric(series: pd.Series, col: str, ctx: str) -> Tuple[pd.Series, List[str]]:
    num = pd.to_numeric(series, errors="coerce")
    if num.isna().any():
        return num, [f"{ctx}: column '{col}' contains non-numeric values"]
    if not np.isfinite(num.to_numpy(float)).all():
        return num, [f"{ctx}: column '{col}' must be finite"]
    return num, []


def validate_manifest(manifest: Dict[str, Any]) -> List[str]:
    """Validate required fields and top-level assumptions in manifest."""
    errs = [
        f"manifest: missing required key '{k}'"
        for k in REQUIRED_MANIFEST_KEYS
        if k not in manifest
    ]
    out = manifest.get("outputs", {})
    if not isinstance(out, dict):
        errs.append("manifest: outputs must be an object")
    else:
        for k in ("tracks_2d", "pose_3d"):
            if k not in out or not str(out.get(k, "")).strip():
                errs.append(f"manifest: outputs.{k} is required")
    assump = manifest.get("assumptions", {})
    mp = assump.get("max_persons") if isinstance(assump, dict) else None
    if isinstance(mp, bool) or not isinstance(mp, int) or mp < 1:
        errs.append("manifest: assumptions.max_persons must be an integer >= 1")
    exact = (
        assump.get("enforce_exact_person_count", False)
        if isinstance(assump, dict)
        else False
    )
    if not isinstance(exact, bool):
        errs.append("manifest: assumptions.enforce_exact_person_count must be boolean")
    return errs


def _validate_common_table(
    df: pd.DataFrame,
    req_cols: List[str],
    num_cols: List[str],
    conf_col: str,
    ctx: str,
    max_persons: int,
    enforce_exact: bool,
    expected_labels: Optional[Set[str]],
    *,
    distinct: bool,
) -> Tuple[Dict[str, pd.Series], List[str]]:
    errs = [f"{ctx}: missing required column '{c}'" for c in req_cols if c not in df]
    if errs:
        return {}, errs
    if df.empty:
        return {}, [f"{ctx}: file is empty"]
    parsed: Dict[str, pd.Series] = {}
    for col in num_cols:
        parsed[col], ce = _to_numeric(df[col], col, ctx)
        errs.extend(ce)
    if errs:
        return parsed, errs

    fidx, ts = parsed["frame_idx"], parsed["timestamp_s"]
    tid, conf = parsed["track_id"].astype(int), parsed[conf_col]
    labels = df["track_label"].astype(str)
    if (fidx < 0).any() or (fidx % 1 != 0).any():
        errs.append(f"{ctx}: frame_idx must be non-negative")
    if (ts < 0).any():
        errs.append(f"{ctx}: timestamp_s must be non-negative")
    if ((conf < 0) | (conf > 1)).any():
        errs.append(f"{ctx}: {conf_col} must be in [0, 1]")

    exp_ids, uniq_ids = set(range(int(max_persons))), set(tid.unique().tolist())
    if not uniq_ids:
        errs.append(f"{ctx}: track_id set cannot be empty")
    if not uniq_ids.issubset(exp_ids):
        errs.append(
            f"{ctx}: track_id values must be within {sorted(exp_ids)}, "
            f"found {sorted(uniq_ids)}"
        )
    if enforce_exact and uniq_ids != exp_ids:
        errs.append(
            f"{ctx}: expected full track_id set {sorted(exp_ids)}, "
            f"found {sorted(uniq_ids)}"
        )
    if expected_labels is not None:
        uniq_l = set(labels.unique().tolist())
        bad_l = (
            uniq_l != expected_labels
            if enforce_exact
            else not uniq_l.issubset(expected_labels)
        )
        if bad_l:
            errs.append(
                f"{ctx}: expected track_label set {sorted(expected_labels)}, "
                f"found {sorted(uniq_l)}"
            )

    grp = tid.groupby(fidx)
    cnts = grp.nunique() if distinct else grp.count()
    noun = "distinct track_id" if distinct else "tracks"
    bad = (
        cnts[cnts != max_persons]
        if enforce_exact
        else cnts[(cnts < 1) | (cnts > max_persons)]
    )
    if not bad.empty:
        rule = (
            f"exactly {max_persons}"
            if enforce_exact
            else f"between 1 and {max_persons}"
        )
        bad_f = sorted(bad.index.astype(int).tolist())
        errs.append(
            f"{ctx}: each frame must contain {rule} {noun}; bad frame_idx: {bad_f}"
        )

    ts_grp = ts.groupby(fidx)
    if (ts_grp.nunique(dropna=False) != 1).any():
        errs.append(f"{ctx}: timestamp_s must be consistent within each frame")
    if not ts_grp.first().sort_index().is_monotonic_increasing:
        errs.append(f"{ctx}: timestamp_s must increase with frame_idx")
    lmap = pd.DataFrame({"t": tid, "l": labels}).groupby("t")["l"].nunique(dropna=False)
    inconsistent = lmap[lmap != 1]
    if not inconsistent.empty:
        ids = ", ".join(map(str, inconsistent.index.tolist()))
        errs.append(f"{ctx}: inconsistent label mapping for track_id(s): {ids}")
    return parsed, errs


def validate_tracks_2d(
    tracks_df: pd.DataFrame,
    max_persons: int = 2,
    enforce_exact_person_count: bool = True,
    expected_track_labels: Optional[Set[str]] = None,
) -> List[str]:
    """Validate 2D tracking table."""
    num_cols = [c for c in REQUIRED_TRACK_COLUMNS if c != "track_label"]
    p, errs = _validate_common_table(
        tracks_df,
        REQUIRED_TRACK_COLUMNS,
        num_cols,
        "track_confidence",
        "tracks_2d",
        max_persons,
        enforce_exact_person_count,
        expected_track_labels,
        distinct=False,
    )
    if p:
        bad_box = (p["bbox_x2"] - p["bbox_x1"] <= 0) | (
            p["bbox_y2"] - p["bbox_y1"] <= 0
        )
        if bad_box.any():
            errs.append("tracks_2d: bbox_x2/y2 must be greater than bbox_x1/y1")
        if tracks_df.duplicated(subset=["frame_idx", "track_id"]).any():
            errs.append("tracks_2d: duplicate rows for (frame_idx, track_id)")
    return errs


def validate_pose_3d(
    pose_df: pd.DataFrame,
    max_persons: int = 2,
    enforce_exact_person_count: bool = True,
    expected_track_labels: Optional[Set[str]] = None,
) -> List[str]:
    """Validate 3D pose table."""
    num_cols = [
        c for c in REQUIRED_POSE_COLUMNS if c not in {"track_label", "keypoint_name"}
    ]
    p, errs = _validate_common_table(
        pose_df,
        REQUIRED_POSE_COLUMNS,
        num_cols,
        "keypoint_confidence",
        "pose_3d",
        max_persons,
        enforce_exact_person_count,
        expected_track_labels,
        distinct=True,
    )
    if p:
        if pose_df["keypoint_name"].astype(str).str.strip().eq("").any():
            errs.append("pose_3d: keypoint_name must be non-empty")
        if pose_df.duplicated(subset=["frame_idx", "track_id", "keypoint_name"]).any():
            errs.append(
                "pose_3d: duplicate rows for (frame_idx, track_id, keypoint_name)"
            )
    return errs


def _read_csv_safe(path: Path, ctx: str) -> Tuple[Optional[pd.DataFrame], List[str]]:
    if not path.is_file():
        return None, [f"{ctx}: file not found '{path.name}'"]
    try:
        return pd.read_csv(path), []
    except pd.errors.EmptyDataError:
        return None, [f"{ctx}: file is empty"]


def _frame_track_pairs(df: pd.DataFrame) -> Set[Tuple[int, int]]:
    f = pd.to_numeric(df["frame_idx"], errors="coerce").dropna().astype(int)
    t = pd.to_numeric(df["track_id"], errors="coerce").dropna().astype(int)
    return set(zip(f, t))


def validate_session_output(session_dir: Path | str) -> ValidationResult:
    """Validate ``manifest.json``, ``tracks_2d.csv``, ``pose_3d.csv``, and cross-file links."""
    root = Path(session_dir)
    mp = root / "manifest.json"
    if not mp.is_file():
        return ValidationResult(False, ["manifest: manifest.json not found"])
    try:
        manifest = json.loads(mp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return ValidationResult(False, [f"manifest: invalid JSON ({exc})"])

    errs = validate_manifest(manifest)
    out = (
        manifest.get("outputs", {}) if isinstance(manifest.get("outputs"), dict) else {}
    )
    assump = manifest.get("assumptions", {})
    if not isinstance(assump, dict):
        assump = {}
    mp_raw = assump.get("max_persons", 2)
    max_p = (
        int(mp_raw) if isinstance(mp_raw, int) and not isinstance(mp_raw, bool) else 2
    )
    exact_raw = assump.get("enforce_exact_person_count", False)
    exact = exact_raw if isinstance(exact_raw, bool) else False
    pol = str(assump.get("id_policy", ""))
    two_role = (
        "parent_larger_child_smaller_with_temporal_consistency" in pol
        or pol.startswith("offline_")
    )
    exp_lbl = {"parent", "child"} if max_p == 2 and two_role else None

    t_rel, p_rel = (
        str(out.get("tracks_2d", "")).strip(),
        str(out.get("pose_3d", "")).strip(),
    )
    t_df, te = (
        _read_csv_safe(root / t_rel, "tracks_2d")
        if t_rel
        else (None, ["tracks_2d: file not found ''"])
    )
    p_df, pe = (
        _read_csv_safe(root / p_rel, "pose_3d")
        if p_rel
        else (None, ["pose_3d: file not found ''"])
    )
    errs.extend(te + pe)
    if t_df is not None:
        errs.extend(validate_tracks_2d(t_df, max_p, exact, exp_lbl))
    if p_df is not None:
        errs.extend(validate_pose_3d(p_df, max_p, exact, exp_lbl))
    if t_df is not None and p_df is not None:
        req = {"frame_idx", "track_id"}
        if req.issubset(t_df.columns) and req.issubset(p_df.columns):
            t_ids = set(
                pd.to_numeric(t_df["track_id"], errors="coerce").dropna().astype(int)
            )
            p_ids = set(
                pd.to_numeric(p_df["track_id"], errors="coerce").dropna().astype(int)
            )
            if t_ids != p_ids:
                errs.append(
                    "cross-check: track_id sets differ between tracks_2d and pose_3d"
                )
            elif _frame_track_pairs(t_df) != _frame_track_pairs(p_df):
                errs.append(
                    "cross-check: (frame_idx, track_id) pairs differ between tracks_2d and pose_3d"
                )
    return ValidationResult(is_valid=not errs, errors=errs)

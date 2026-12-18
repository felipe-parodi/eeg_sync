"""Block-based track filtering for parent-child analysis."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from video_analysis._common import bbox_areas, build_cli_parser, parse_time, slice_time

_parse_time = parse_time


@dataclass
class BlockDef:
    """A named time block within the video."""

    name: str
    start_time: str
    end_time: str


@dataclass
class AnchorAnnotation:
    """User-supplied parent/child labeling at one anchor frame."""

    frame_idx: int
    parent_track_id: Optional[int] = None
    child_track_id: Optional[int] = None
    skipped: bool = False

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AnchorAnnotation":
        """Parse one anchor from a JSON object."""
        p, c = payload.get("parent_track_id"), payload.get("child_track_id")
        return cls(
            int(payload["frame_idx"]),
            None if p is None else int(p),
            None if c is None else int(c),
            bool(payload.get("skipped", False)),
        )


def parse_anchors_file(path: Path) -> List[AnchorAnnotation]:
    """Read a JSON list of anchor objects from disk."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Anchors file must be a JSON list, got {type(raw).__name__}")
    return [AnchorAnnotation.from_dict(entry) for entry in raw]


@dataclass
class TrackFilterConfig:
    """Configuration for block-based track filtering."""

    session_dir: str
    camera: str = "camera_a"
    blocks: List[BlockDef] = field(default_factory=list)
    source_fps: float = 30.0
    n_keep: int = 2
    relink_anchor_seconds: float = 4.0
    relink_min_run_seconds: float = 0.5
    relink_min_size_ratio: float = 1.3
    use_global_role_anchors: bool = True
    global_anchor_min_frames: int = 30
    anchors: List[AnchorAnnotation] = field(default_factory=list)


def _role_label(track_id: int) -> str:
    return {0: "parent", 1: "child"}.get(int(track_id), f"person_{int(track_id):02d}")


def _active_anchors(anchors: List[AnchorAnnotation]) -> List[AnchorAnnotation]:
    return [
        a
        for a in anchors
        if not a.skipped
        and a.parent_track_id is not None
        and a.child_track_id is not None
    ]


def _detect_track_swaps(
    block: pd.DataFrame,
    track_a: int,
    track_b: int,
    anchor_s: float,
    min_run_s: float,
    min_ratio: float,
) -> List[Tuple[float, float]]:
    sub = block[block["track_id"].isin([track_a, track_b])].copy()
    if sub.empty:
        return []
    sub["_area"] = bbox_areas(sub)

    def _anchor(tid: int) -> float:
        r = sub[sub["track_id"] == tid].sort_values("timestamp_s")
        if r.empty:
            return float("nan")
        t0 = float(r["timestamp_s"].iloc[0])
        return float(r.loc[r["timestamp_s"] <= t0 + anchor_s, "_area"].mean())

    a_a, a_b = _anchor(track_a), _anchor(track_b)
    if pd.isna(a_a) or pd.isna(a_b):
        return []
    sm, lg = min(a_a, a_b), max(a_a, a_b)
    if sm <= 0 or lg / sm < min_ratio:
        return []

    paired = sub.pivot_table(
        index="timestamp_s", columns="track_id", values="_area", aggfunc="first"
    ).dropna(subset=[track_a, track_b])
    if paired.empty:
        return []
    orig = (paired[track_a] - a_a).abs() + (paired[track_b] - a_b).abs()
    swap = (paired[track_a] - a_b).abs() + (paired[track_b] - a_a).abs()
    padded = np.concatenate([[False], (swap < orig).to_numpy(bool), [False]])
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1]) - 1
    ts = paired.index.to_numpy(dtype=float)
    return [
        (float(ts[s]), float(ts[e]))
        for s, e in zip(starts, ends)
        if ts[e] - ts[s] >= min_run_s
    ]


def _apply_track_swaps(
    df: pd.DataFrame, a: int, b: int, ranges: List[Tuple[float, float]]
) -> None:
    for s, e in ranges:
        in_r = (df["timestamp_s"] >= s) & (df["timestamp_s"] <= e)
        fa, fb = in_r & (df["track_id"] == a), in_r & (df["track_id"] == b)
        df.loc[fa, "track_id"] = b
        df.loc[fb, "track_id"] = a


def _classify_tracks_by_session_size(
    tracks_df: pd.DataFrame, min_frames: int
) -> Dict[int, str]:
    if tracks_df.empty:
        return {}
    areas = bbox_areas(tracks_df)
    thr = float(areas.median())
    if thr <= 0:
        return {}
    stats = (
        tracks_df.assign(_a=areas)
        .groupby("track_id")
        .agg(med=("_a", "median"), n=("frame_idx", "nunique"))
    )
    return {
        int(tid): ("parent_like" if row["med"] >= thr else "child_like")
        for tid, row in stats.iterrows()
        if row["n"] >= min_frames
    }


def _select_block_roles_with_anchors(
    block: pd.DataFrame, track_class: Dict[int, str], n_keep: int
) -> List[Tuple[int, str, float]]:
    if block.empty:
        return []
    counts = block.groupby("track_id")["frame_idx"].nunique()
    top_ids = [int(t) for t in counts.nlargest(n_keep).index]
    if not top_ids:
        return []
    sub = block[block["track_id"].isin(top_ids)]
    areas = sub.assign(_a=bbox_areas(sub)).groupby("track_id")["_a"].mean()

    p_c = sorted(
        (t for t in top_ids if track_class.get(t) == "parent_like"),
        key=lambda t: counts[t],
        reverse=True,
    )
    c_c = sorted(
        (t for t in top_ids if track_class.get(t) == "child_like"),
        key=lambda t: counts[t],
        reverse=True,
    )
    parent, child = (p_c[0] if p_c else None), (c_c[0] if c_c else None)
    if parent is None and child is None:
        ordered = [int(t) for t in areas.sort_values(ascending=False).index]
        parent = ordered[0] if ordered else None
        child = ordered[1] if len(ordered) >= 2 else None
    elif parent is None:
        rem = [t for t in top_ids if t != child]
        parent = max(rem, key=lambda t: areas[t]) if rem else None
    elif child is None:
        rem = [t for t in top_ids if t != parent]
        child = min(rem, key=lambda t: areas[t]) if rem else None

    result: List[Tuple[int, str, float]] = []
    used: set[int] = set()
    for tid, role in ((parent, "parent"), (child, "child")):
        if tid is not None and len(result) < n_keep:
            result.append((int(tid), role, float(areas[tid])))
            used.add(int(tid))
    for tid in areas.sort_values(ascending=False).index:
        if int(tid) not in used and len(result) < n_keep:
            result.append((int(tid), _role_label(len(result)), float(areas[tid])))
            used.add(int(tid))
    return result


def _roles_from_user_anchors(
    df: pd.DataFrame, anchors: List[AnchorAnnotation]
) -> pd.Series:
    """Per-row role (0=parent, 1=child, NaN=dropped) from nearest active anchor."""
    active = sorted(_active_anchors(anchors), key=lambda a: a.frame_idx)
    if not active or df.empty:
        return pd.Series(np.nan, index=df.index, dtype=float)
    af = np.array([a.frame_idx for a in active], dtype=float)
    pids = np.array([a.parent_track_id for a in active], dtype=int)
    cids = np.array([a.child_track_id for a in active], dtype=int)
    rf = df["frame_idx"].to_numpy(dtype=float)
    nearest = np.argmin(np.abs(rf[:, None] - af[None, :]), axis=1)
    tids = df["track_id"].to_numpy(dtype=int)
    roles = np.full(len(df), np.nan)
    roles[tids == pids[nearest]] = 0.0
    roles[tids == cids[nearest]] = 1.0
    return pd.Series(roles, index=df.index)


def _filter_and_write_csv(
    df: pd.DataFrame,
    out_path: Path,
    slice_fn: Callable[[pd.DataFrame], List[pd.DataFrame]],
) -> pd.DataFrame:
    parts = slice_fn(df)
    res = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=df.columns)
    )
    res.to_csv(out_path, index=False)
    print(f"[filter] wrote {out_path} ({len(res)} rows)")
    return res


def _filter_tracks_with_user_anchors(
    config: TrackFilterConfig,
    tracks_df: pd.DataFrame,
    pose_df: Optional[pd.DataFrame],
    blocks: List[BlockDef],
    camera_dir: Path,
) -> Dict[str, Any]:
    active = _active_anchors(config.anchors)
    ranges = [
        (b.name, parse_time(b.start_time), parse_time(b.end_time)) for b in blocks
    ]
    block_summaries: List[Dict[str, Any]] = []

    def _slice(df: pd.DataFrame, record: bool) -> List[pd.DataFrame]:
        roles = _roles_from_user_anchors(df, active)
        out: List[pd.DataFrame] = []
        for name, s, e in ranges:
            mask = (df["timestamp_s"] >= s) & (df["timestamp_s"] < e)
            keep = roles[mask].notna()
            kept = df[mask][keep].copy()
            kept["track_id"] = roles[mask][keep].astype(int).to_numpy()
            if "track_label" in kept.columns:
                kept["track_label"] = kept["track_id"].map(_role_label)
            out.append(kept)
            if record:
                n_p = int((kept["track_id"] == 0).sum()) if not kept.empty else 0
                n_c = int((kept["track_id"] == 1).sum()) if not kept.empty else 0
                block_summaries.append(
                    {
                        "name": name,
                        "start_s": s,
                        "end_s": e,
                        "role_source": "user_anchors",
                        "kept_rows": len(kept),
                        "kept_parent_rows": n_p,
                        "kept_child_rows": n_c,
                    }
                )
        return out

    out_t = camera_dir / "tracks_2d_filtered.csv"
    res = _filter_and_write_csv(tracks_df, out_t, lambda d: _slice(d, True))
    summary: Dict[str, Any] = {
        "blocks": block_summaries,
        "tracks_output": str(out_t),
        "total_rows": len(res),
        "unique_frames": int(res["frame_idx"].nunique()) if not res.empty else 0,
        "role_source": "user_anchors",
        "anchors_used": len(active),
        "anchors_total": len(config.anchors),
    }
    if pose_df is not None:
        out_p = camera_dir / "pose_3d_filtered.csv"
        _filter_and_write_csv(pose_df, out_p, lambda d: _slice(d, False))
        summary["pose_output"] = str(out_p)
    return summary


def identify_top_tracks(
    tracks_df: pd.DataFrame, start_frame: int, end_frame: int, n_keep: int = 2
) -> List[Tuple[int, str, float]]:
    """Identify the top-N most persistent tracks in a frame range."""
    m = (tracks_df["frame_idx"] >= start_frame) & (tracks_df["frame_idx"] <= end_frame)
    return _select_block_roles_with_anchors(tracks_df[m], {}, n_keep)


def identify_top_tracks_by_time(
    tracks_df: pd.DataFrame, start_s: float, end_s: float, n_keep: int = 2
) -> List[Tuple[int, str, float]]:
    """Identify the top-N most persistent tracks in a half-open timestamp range."""
    return _select_block_roles_with_anchors(
        slice_time(tracks_df, start_s, end_s, False), {}, n_keep
    )


def filter_tracks(config: TrackFilterConfig) -> Dict[str, Any]:
    """Run block-based track filtering."""
    cdir = Path(config.session_dir) / config.camera
    t_path, p_path = cdir / "tracks_2d.csv", cdir / "pose_3d.csv"
    if not t_path.exists():
        raise FileNotFoundError(f"Tracks CSV not found: {t_path}")
    tracks_df = pd.read_csv(t_path)
    pose_df = pd.read_csv(p_path) if p_path.exists() else None
    blocks = config.blocks or []

    if _active_anchors(config.anchors):
        return _filter_tracks_with_user_anchors(
            config, tracks_df, pose_df, blocks, cdir
        )

    tclass = (
        _classify_tracks_by_session_size(tracks_df, config.global_anchor_min_frames)
        if config.use_global_role_anchors
        else {}
    )
    block_summaries: List[Dict[str, Any]] = []
    block_remaps: List[Tuple[float, float, Dict[int, int]]] = []
    for blk in blocks:
        s, e = parse_time(blk.start_time), parse_time(blk.end_time)
        swaps: List[Tuple[float, float]] = []
        if config.relink_anchor_seconds > 0 and config.n_keep >= 2:
            pre = _select_block_roles_with_anchors(
                slice_time(tracks_df, s, e, False), tclass, 2
            )
            if len(pre) == 2:
                swaps = _detect_track_swaps(
                    slice_time(tracks_df, s, e, False),
                    pre[0][0],
                    pre[1][0],
                    config.relink_anchor_seconds,
                    config.relink_min_run_seconds,
                    config.relink_min_size_ratio,
                )
                if swaps:
                    _apply_track_swaps(tracks_df, pre[0][0], pre[1][0], swaps)
                    if pose_df is not None:
                        _apply_track_swaps(pose_df, pre[0][0], pre[1][0], swaps)
        top = _select_block_roles_with_anchors(
            slice_time(tracks_df, s, e, False), tclass, config.n_keep
        )
        block_remaps.append((s, e, {tid: i for i, (tid, _, _) in enumerate(top)}))
        block_summaries.append(
            {
                "name": blk.name,
                "start_s": s,
                "end_s": e,
                "tracks": [
                    {
                        "original_id": tid,
                        "new_id": i,
                        "role": role,
                        "avg_bbox_area": round(a, 1),
                    }
                    for i, (tid, role, a) in enumerate(top)
                ],
                "relink_swaps": [{"start_s": rs, "end_s": re_} for rs, re_ in swaps],
            }
        )

    def _slice_remapped(df: pd.DataFrame) -> List[pd.DataFrame]:
        out: List[pd.DataFrame] = []
        for s, e, remap in block_remaps:
            sub = slice_time(df, s, e, False)
            sub = sub[sub["track_id"].isin(remap)].copy()
            sub["track_id"] = sub["track_id"].map(remap)
            sub["track_label"] = sub["track_id"].map(_role_label)
            out.append(sub)
        return out

    out_t = cdir / "tracks_2d_filtered.csv"
    res = _filter_and_write_csv(tracks_df, out_t, _slice_remapped)
    summary: Dict[str, Any] = {
        "blocks": block_summaries,
        "tracks_output": str(out_t),
        "total_rows": len(res),
        "unique_frames": int(res["frame_idx"].nunique()) if not res.empty else 0,
    }
    if pose_df is not None:
        out_p = cdir / "pose_3d_filtered.csv"
        _filter_and_write_csv(pose_df, out_p, _slice_remapped)
        summary["pose_output"] = str(out_p)
    return summary


def parse_blocks_string(blocks_str: str) -> List[BlockDef]:
    """Parse CLI blocks string like ``name,start,end;name,start,end``."""
    blocks = []
    for entry in blocks_str.split(";"):
        parts = [p.strip() for p in entry.strip().split(",")]
        if len(parts) != 3:
            raise ValueError(
                f"Invalid block definition: {entry!r}. Expected: name,start,end"
            )
        blocks.append(BlockDef(*parts))
    return blocks


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    specs = [
        ("--session-dir", str),
        ("--camera", "camera_a", str),
        ("--blocks", str),
        ("--source-fps", 30.0, float),
        ("--n-keep", 2, int),
        ("--anchors-json", None, str),
    ]
    return build_cli_parser(
        "video-filter-tracks", "Filter tracks by task blocks.", specs
    )


def main() -> None:
    """CLI entry point."""
    a = build_arg_parser().parse_args()
    anchors = parse_anchors_file(Path(a.anchors_json)) if a.anchors_json else []
    cfg = TrackFilterConfig(
        a.session_dir,
        a.camera,
        parse_blocks_string(a.blocks),
        a.source_fps,
        a.n_keep,
        anchors=anchors,
    )
    print(json.dumps(filter_tracks(cfg), indent=2))


if __name__ == "__main__":
    main()

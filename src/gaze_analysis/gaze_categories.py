"""Frame-level parent-child gaze categories and heatmap overlap."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

CATEGORIES = [
    "mutual_gaze",
    "joint_attention",
    "parent_watching",
    "child_watching",
    "both_watching",
    "independent",
    "unknown",
]
INOUT_THRESHOLD = 0.5
FACE_SCALE = 1.5
JOINT_HEAD_HEIGHTS = 1.5
CHANCE_SHIFT_S = 60.0
MIN_CHANCE_SHIFT_S = 20.0
CATEGORY_COLORS = {
    "mutual_gaze": "#009E73",
    "joint_attention": "#0072B2",
    "parent_watching": "#E69F00",
    "child_watching": "#CC79A7",
    "both_watching": "#D55E00",
    "independent": "#999999",
    "unknown": "#DDDDDD",
}
Box = Optional[Tuple[float, float, float, float]]


def _boxes(series: pd.Series) -> np.ndarray:
    out = np.full((len(series), 4), np.nan)
    for i, box in enumerate(series):
        if box is not None and not (isinstance(box, float) and np.isnan(box)):
            out[i] = box
    return out


def _inside(
    x: np.ndarray, y: np.ndarray, box: np.ndarray, scale: float = 1.0
) -> np.ndarray:
    cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2
    hw, hh = (box[:, 2] - box[:, 0]) / 2 * scale, (box[:, 3] - box[:, 1]) / 2 * scale
    with np.errstate(invalid="ignore"):
        hit = (np.abs(x - cx) <= hw) & (np.abs(y - cy) <= hh)
    return hit & np.isfinite(box).all(axis=1) & np.isfinite(x) & np.isfinite(y)


def _nominal_step(values: np.ndarray) -> float:
    diffs = np.diff(values)
    pos = diffs[np.isfinite(diffs) & (diffs > 0)]
    return (
        1.0
        if len(pos) == 0
        else float(np.median(pos) if len(pos) >= 3 else np.min(pos))
    )


def classify_frames(frames: pd.DataFrame) -> pd.Series:
    """Assign one gaze category per frame."""
    p_head, c_head = _boxes(frames["p_head"]), _boxes(frames["c_head"])
    p_body, c_body = _boxes(frames["p_body"]), _boxes(frames["c_body"])
    px, py = frames["p_gx"].to_numpy(float), frames["p_gy"].to_numpy(float)
    cx, cy = frames["c_gx"].to_numpy(float), frames["c_gy"].to_numpy(float)
    p_in = (
        np.isfinite(px)
        & np.isfinite(py)
        & (frames["p_in"].to_numpy(float) >= INOUT_THRESHOLD)
    )
    c_in = (
        np.isfinite(cx)
        & np.isfinite(cy)
        & (frames["c_in"].to_numpy(float) >= INOUT_THRESHOLD)
    )

    p_face = p_in & _inside(px, py, c_head, FACE_SCALE)
    c_face = c_in & _inside(cx, cy, p_head, FACE_SCALE)
    p_on = p_face | (p_in & _inside(px, py, c_body))
    c_on = c_face | (c_in & _inside(cx, cy, p_body))

    ph, ch = p_head[:, 3] - p_head[:, 1], c_head[:, 3] - c_head[:, 1]
    p_ok, c_ok = np.isfinite(ph) & (ph > 0), np.isfinite(ch) & (ch > 0)
    head_h = np.where(
        p_ok & c_ok, 0.5 * (ph + ch), np.where(p_ok, ph, np.where(c_ok, ch, np.nan))
    )
    with np.errstate(invalid="ignore"):
        close = np.hypot(px - cx, py - cy) <= JOINT_HEAD_HEIGHTS * head_h
    known = (
        p_in
        & c_in
        & np.isfinite(p_body).all(axis=1)
        & np.isfinite(c_body).all(axis=1)
        & np.isfinite(head_h)
    )

    cats = np.select(
        [p_face & c_face, p_on & c_on, p_on, c_on, known & close, known],
        [
            "mutual_gaze",
            "both_watching",
            "parent_watching",
            "child_watching",
            "joint_attention",
            "independent",
        ],
        default="unknown",
    )
    return pd.Series(cats, index=frames.index, name="gaze_category")


def absorb_blips(
    categories: pd.Series, frame_idx: pd.Series, timestamps: Optional[pd.Series] = None
) -> pd.Series:
    """Relabel one-frame blips between equal neighbors (immutable, gap-aware)."""
    orig = categories.to_numpy(object)
    if len(orig) < 3:
        return pd.Series(orig.copy(), index=categories.index, name=categories.name)
    coords = (
        timestamps.to_numpy(float)
        if timestamps is not None
        else frame_idx.to_numpy(float)
    )
    diffs = np.diff(coords)
    step = _nominal_step(coords)
    ok = np.isfinite(diffs) & (diffs > 0) & (diffs <= 1.5 * step)
    replace = (orig[:-2] == orig[2:]) & (orig[1:-1] != orig[:-2]) & ok[:-1] & ok[1:]
    cats = orig.copy()
    cats[1:-1] = np.where(replace, orig[:-2], orig[1:-1])
    return pd.Series(cats, index=categories.index, name=categories.name)


def category_shares(categories: pd.Series) -> dict[str, float]:
    """Percent of frames in each category (all categories, summing to 100)."""
    counts = categories.value_counts()
    total = max(1, len(categories))
    return {f"{c}_pct": float(counts.get(c, 0) / total * 100) for c in CATEGORIES}


def _multi_shifts(frames: pd.DataFrame, shift_rows: int, max_shifts: int) -> list[int]:
    n = len(frames)
    fb = [shift_rows % n or n // 2]
    if "timestamp_s" not in frames.columns:
        return fb
    ts = frames["timestamp_s"].to_numpy(float)
    if float(ts[-1] - ts[0]) < 2.0 * MIN_CHANCE_SHIFT_S:
        return fb
    dt = _nominal_step(ts)
    lo = max(1, int(np.ceil(MIN_CHANCE_SHIFT_S / dt - 1e-9)))
    if 2 * lo > n:
        return fb
    shifts = list(range(lo, n - lo + 1, max(1, int(round(10.0 / dt)))))
    if not shifts:
        return fb
    if len(shifts) > max_shifts:
        keep = np.linspace(0, len(shifts) - 1, max_shifts).round().astype(int)
        shifts = [shifts[i] for i in sorted(set(keep))]
    return shifts


def chance_shares(
    frames: pd.DataFrame,
    shift_rows: int = 0,
    *,
    smooth: bool = True,
    max_shifts: int = 10,
) -> dict[str, float]:
    """Symmetric multi-shift chance shares shifting child gaze + boxes together."""
    n = len(frames)
    if n < 2:
        return category_shares(pd.Series([], dtype=object))
    cols = ("c_gx", "c_gy", "c_in", "c_head", "c_body")
    arrs = {c: frames[c].to_numpy(object) for c in cols}
    base = np.arange(n)
    ts_col = frames["timestamp_s"] if "timestamp_s" in frames.columns else None
    per_shift = []
    for shift in _multi_shifts(frames, shift_rows, max_shifts):
        idx = (base + shift) % n
        shifted = frames.copy()
        for c, a in arrs.items():
            shifted[c] = a[idx]
        cats = classify_frames(shifted)
        if smooth:
            cats = absorb_blips(cats, shifted["frame_idx"], ts_col)
        per_shift.append(category_shares(cats))
    return {k: float(np.mean([s[k] for s in per_shift])) for k in per_shift[0]}


def build_frame_table(
    gaze_df: pd.DataFrame,
    head_boxes_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    image_size: Tuple[int, int],
    parent_id: int = 0,
    child_id: int = 1,
) -> pd.DataFrame:
    """Join both people's gaze, head boxes and body boxes, one row per frame."""
    w, h = image_size
    scale = np.array([w, h, w, h], dtype=float)

    def per_track(tid: int, pfx: str) -> pd.DataFrame:
        g = gaze_df[gaze_df["track_id"] == tid]
        out = pd.DataFrame(
            {
                "frame_idx": g["frame_idx"].astype(int).to_numpy(),
                "timestamp_s": g["timestamp_s"].to_numpy(float),
                f"{pfx}_gx": g["gaze_peak_x"].to_numpy(float) * w,
                f"{pfx}_gy": g["gaze_peak_y"].to_numpy(float) * h,
                f"{pfx}_in": (
                    g["inout_score"].to_numpy(float)
                    if "inout_score" in g
                    else np.ones(len(g))
                ),
            }
        )
        hmap = {
            int(r.frame_idx): tuple(
                np.array([r.head_x1, r.head_y1, r.head_x2, r.head_y2]) * scale
            )
            for r in head_boxes_df[head_boxes_df["track_id"] == tid].itertuples(
                index=False
            )
        }
        bmap = {
            int(r.frame_idx): (
                float(r.bbox_x1),
                float(r.bbox_y1),
                float(r.bbox_x2),
                float(r.bbox_y2),
            )
            for r in tracks_df[tracks_df["track_id"] == tid].itertuples(index=False)
        }
        out[f"{pfx}_head"] = [hmap.get(f) for f in out["frame_idx"]]
        out[f"{pfx}_body"] = [bmap.get(f) for f in out["frame_idx"]]
        return out

    p = per_track(parent_id, "p")
    c = per_track(child_id, "c").drop(columns="timestamp_s")
    return p.merge(c, on="frame_idx").sort_values("frame_idx").reset_index(drop=True)


def gaze_categories(frames: pd.DataFrame, smooth: bool = True) -> pd.DataFrame:
    """Classify a frame table and absorb one-frame blips."""
    cats = classify_frames(frames)
    if smooth:
        cats = absorb_blips(cats, frames["frame_idx"], frames.get("timestamp_s"))
    return pd.DataFrame(
        {
            "frame_idx": frames["frame_idx"].to_numpy(),
            "timestamp_s": frames["timestamp_s"].to_numpy(),
            "gaze_category": cats.to_numpy(),
        }
    )


def chance_shift_rows(frames: pd.DataFrame, shift_s: float = CHANCE_SHIFT_S) -> int:
    """Rows corresponding to ``shift_s`` (0 when block span < 40 s)."""
    if len(frames) < 3:
        return 0
    ts = frames["timestamp_s"].to_numpy(float)
    shift = min(shift_s, float(ts[-1] - ts[0]) / 2)
    if shift < MIN_CHANCE_SHIFT_S:
        return 0
    dt = _nominal_step(ts)
    rows = int(round(shift / dt)) if dt > 0 else 0
    return min(len(frames) // 2, rows) if rows >= 1 else 0


def heatmap_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap (0..1) of two gaze heatmaps after median background removal."""
    out = []
    for hm in (a, b):
        arr = np.asarray(hm, dtype=float)
        h = np.clip(arr - np.median(arr), 0.0, None)
        s = float(h.sum())
        if not np.isfinite(s) or s <= 0.0:
            return 0.0
        out.append(h / s)
    return float(np.minimum(out[0], out[1]).sum())


def heatmap_overlap_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized background-removed overlap for ``N`` paired heatmaps."""
    if len(a) == 0:
        return np.zeros(0, dtype=np.float64)
    af = np.asarray(a, dtype=np.float32).reshape(len(a), -1)
    bf = np.asarray(b, dtype=np.float32).reshape(len(b), -1)
    ah = np.clip(af - np.median(af, axis=1, keepdims=True), 0.0, None)
    bh = np.clip(bf - np.median(bf, axis=1, keepdims=True), 0.0, None)
    sa, sb = ah.sum(axis=1, keepdims=True), bh.sum(axis=1, keepdims=True)
    ok = np.isfinite(sa[:, 0]) & np.isfinite(sb[:, 0]) & (sa[:, 0] > 0) & (sb[:, 0] > 0)
    out = np.zeros(len(a), dtype=np.float64)
    if ok.any():
        out[ok] = np.minimum(ah[ok] / sa[ok], bh[ok] / sb[ok]).sum(axis=1)
    return out

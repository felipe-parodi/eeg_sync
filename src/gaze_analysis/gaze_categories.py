"""Frame-level parent-child gaze categories and heatmap I/O helpers.

Each person's gaze point (from the gaze model) is located relative to the other
person's head and body boxes, in pixels:

- ``mutual_gaze``: each gaze point lands on the other's face (head box
  enlarged 1.5x).
- ``joint_attention``: both look at something in view, neither lands on the
  other's face, and their gaze points are within 1.5 max head-heights of each
  other (evaluated before body-box watching so shared objects held in a lap,
  such as a storybook, classify as joint attention).
- ``parent_watching`` / ``child_watching``: one gaze point lands on the other
  person (face or body) and the other's gaze does not land on them.
- ``both_watching``: each looks at the other, but not face to face.
- ``independent``: both look at something in view, at different things.
- ``unknown``: a gaze is out of frame (model in/out score < 0.5), a box is
  missing, or a 1-frame diffuse teleport spike was detected, and no watching
  was detected.

Single-frame changes of category are absorbed into the surrounding category.
:func:`chance_shares` gives each category's rate when the child's gaze is
shifted in time, which is the level expected from where people sit alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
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
# Diffuse PaGE 1-frame teleport despike thresholds (normalized image units).
DESPIKE_PEAK_THRESHOLD = 0.22
DESPIKE_JUMP_DIST = 0.35
DESPIKE_RETURN_DIST = 0.20
# Okabe-Ito colorblind-safe palette.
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
    """Stack box tuples into an (N, 4) float array, NaN for missing boxes."""
    out = np.full((len(series), 4), np.nan)
    for i, box in enumerate(series):
        if box is not None and not (isinstance(box, float) and np.isnan(box)):
            out[i] = box
    return out


def _inside(
    x: np.ndarray, y: np.ndarray, box: np.ndarray, scale: float = 1.0
) -> np.ndarray:
    cx = (box[:, 0] + box[:, 2]) / 2
    cy = (box[:, 1] + box[:, 3]) / 2
    hw = (box[:, 2] - box[:, 0]) / 2 * scale
    hh = (box[:, 3] - box[:, 1]) / 2 * scale
    with np.errstate(invalid="ignore"):
        hit = (np.abs(x - cx) <= hw) & (np.abs(y - cy) <= hh)
    return hit & ~np.isnan(box).any(axis=1)


def _infer_image_size(
    frames: pd.DataFrame,
    p_head: np.ndarray,
    c_head: np.ndarray,
    p_body: np.ndarray,
    c_body: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    image_size: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float]:
    """Resolve pixel (width, height) for normalized gaze distance calculations."""
    if image_size is not None and image_size[0] > 0 and image_size[1] > 0:
        return float(image_size[0]), float(image_size[1])
    attr_sz = frames.attrs.get("image_size")
    if (
        isinstance(attr_sz, (tuple, list))
        and len(attr_sz) == 2
        and float(attr_sz[0]) > 0
        and float(attr_sz[1]) > 0
    ):
        return float(attr_sz[0]), float(attr_sz[1])
    if {"image_width", "image_height"} <= set(frames.columns) and len(frames) > 0:
        w = float(frames["image_width"].iloc[0])
        h = float(frames["image_height"].iloc[0])
        if np.isfinite(w) and np.isfinite(h) and w > 0 and h > 0:
            return w, h
    xs = np.concatenate(
        [px, cx, p_head[:, 2], c_head[:, 2], p_body[:, 2], c_body[:, 2]]
    )
    ys = np.concatenate(
        [py, cy, p_head[:, 3], c_head[:, 3], p_body[:, 3], c_body[:, 3]]
    )
    fin_x = xs[np.isfinite(xs)]
    fin_y = ys[np.isfinite(ys)]
    max_x = float(fin_x.max()) if fin_x.size else 1.0
    max_y = float(fin_y.max()) if fin_y.size else 1.0
    if max_x <= 1.0 and max_y <= 1.0:
        return 1.0, 1.0
    return max(max_x, 1.0), max(max_y, 1.0)


def _peak_column(frames: pd.DataFrame, prefix: str) -> Optional[np.ndarray]:
    """Return per-frame peak value array for ``prefix`` if present."""
    for name in (f"{prefix}_peak", f"{prefix}_gaze_peak_value"):
        if name in frames.columns:
            return frames[name].to_numpy(dtype=float)
    return None


def _diffuse_teleport_mask(
    gx: np.ndarray,
    gy: np.ndarray,
    peak: Optional[np.ndarray],
    valid_in: np.ndarray,
    timestamps: Optional[np.ndarray],
    norm_w: float,
    norm_h: float,
) -> np.ndarray:
    """Detect 1-frame diffuse PaGE gaze teleports to treat as ``unknown``."""
    n = len(gx)
    spike = np.zeros(n, dtype=bool)
    if peak is None or n < 3 or norm_w <= 0 or norm_h <= 0:
        return spike
    nx = gx / norm_w
    ny = gy / norm_h
    adj = np.ones(n - 2, dtype=bool)
    if timestamps is not None and len(timestamps) == n:
        ts = np.asarray(timestamps, dtype=float)
        diffs = np.diff(ts)
        pos = diffs[np.isfinite(diffs) & (diffs > 0)]
        if pos.size > 0:
            small = pos[pos <= 1.0]
            dt_med = (
                float(np.median(small)) if small.size > 0 else float(np.median(pos))
            )
            max_dt = max(1.0, 3.0 * dt_med)
            d_prev = ts[1:-1] - ts[:-2]
            d_next = ts[2:] - ts[1:-1]
            adj = (
                np.isfinite(d_prev)
                & np.isfinite(d_next)
                & (d_prev >= 0.0)
                & (d_next >= 0.0)
                & (d_prev <= max_dt)
                & (d_next <= max_dt)
            )
    with np.errstate(invalid="ignore"):
        d_prev_pt = np.hypot(nx[1:-1] - nx[:-2], ny[1:-1] - ny[:-2])
        d_next_pt = np.hypot(nx[1:-1] - nx[2:], ny[1:-1] - ny[2:])
        d_span_pt = np.hypot(nx[2:] - nx[:-2], ny[2:] - ny[:-2])
        mid_spike = (
            adj
            & valid_in[1:-1]
            & valid_in[:-2]
            & valid_in[2:]
            & np.isfinite(peak[1:-1])
            & (peak[1:-1] < DESPIKE_PEAK_THRESHOLD)
            & (d_prev_pt > DESPIKE_JUMP_DIST)
            & (d_next_pt > DESPIKE_JUMP_DIST)
            & (d_span_pt < DESPIKE_RETURN_DIST)
        )
    spike[1:-1] = mid_spike
    return spike


def classify_frames(
    frames: pd.DataFrame,
    *,
    depth_gate: bool = False,
    delta_z_m: float = 0.20,
    image_size: Optional[Tuple[float, float]] = None,
) -> pd.Series:
    """Assign one gaze category per frame.

    Args:
        frames: Table from :func:`build_frame_table` (pixel gaze points
            ``p_gx/p_gy/c_gx/c_gy``, in/out scores ``p_in/c_in``, optional
            ``p_peak/c_peak``, and box tuples ``p_head/c_head/p_body/c_body``;
            ``None`` when missing).
        depth_gate: Opt-in 3D metric depth gating via
            :func:`gaze_analysis.depth_metric.depth_gate_partner_gaze`. When
            True and depth columns (``p_gaze_z_m``, ``c_z_m``, ``c_gaze_z_m``,
            ``p_z_m``) are present in ``frames``, partner-looking hits with
            ``|Z_gaze - Z_partner| > delta_z_m`` are demoted.
        delta_z_m: Maximum metric depth mismatch in meters when ``depth_gate``
            is True (default ``0.20``).
        image_size: Optional ``(width, height)`` in pixels used to normalize
            distances for 1-frame diffuse teleport despiking (inferred from
            ``frames.attrs["image_size"]`` or coordinate bounds when omitted).

    Returns:
        Category per row (index aligned with ``frames``).
    """
    p_head, c_head = _boxes(frames["p_head"]), _boxes(frames["c_head"])
    p_body, c_body = _boxes(frames["p_body"]), _boxes(frames["c_body"])
    p_in = frames["p_in"].to_numpy(float) >= INOUT_THRESHOLD
    c_in = frames["c_in"].to_numpy(float) >= INOUT_THRESHOLD
    px, py = frames["p_gx"].to_numpy(float), frames["p_gy"].to_numpy(float)
    cx, cy = frames["c_gx"].to_numpy(float), frames["c_gy"].to_numpy(float)

    p_peak = _peak_column(frames, "p")
    c_peak = _peak_column(frames, "c")
    ts_arr = (
        frames["timestamp_s"].to_numpy(float)
        if "timestamp_s" in frames.columns
        else None
    )
    if p_peak is not None or c_peak is not None:
        norm_w, norm_h = _infer_image_size(
            frames, p_head, c_head, p_body, c_body, px, py, cx, cy, image_size
        )
        p_spike = _diffuse_teleport_mask(px, py, p_peak, p_in, ts_arr, norm_w, norm_h)
        c_spike = _diffuse_teleport_mask(cx, cy, c_peak, c_in, ts_arr, norm_w, norm_h)
        p_in = p_in & ~p_spike
        c_in = c_in & ~c_spike
    else:
        p_spike = np.zeros(len(frames), dtype=bool)
        c_spike = np.zeros(len(frames), dtype=bool)

    p_face = p_in & _inside(px, py, c_head, FACE_SCALE)
    c_face = c_in & _inside(cx, cy, p_head, FACE_SCALE)
    p_on = p_face | (p_in & _inside(px, py, c_body))
    c_on = c_face | (c_in & _inside(cx, cy, p_body))

    if depth_gate:
        from gaze_analysis.depth_metric import depth_gate_partner_gaze

        if {"p_gaze_z_m", "c_z_m"}.issubset(frames.columns):
            p_gz = frames["p_gaze_z_m"].to_numpy(float)
            c_z = frames["c_z_m"].to_numpy(float)
            p_face, _ = depth_gate_partner_gaze(p_face, p_gz, c_z, delta_z_m=delta_z_m)
            p_on, _ = depth_gate_partner_gaze(p_on, p_gz, c_z, delta_z_m=delta_z_m)
        if {"c_gaze_z_m", "p_z_m"}.issubset(frames.columns):
            c_gz = frames["c_gaze_z_m"].to_numpy(float)
            p_z = frames["p_z_m"].to_numpy(float)
            c_face, _ = depth_gate_partner_gaze(c_face, c_gz, p_z, delta_z_m=delta_z_m)
            c_on, _ = depth_gate_partner_gaze(c_on, c_gz, p_z, delta_z_m=delta_z_m)

    head_h = np.fmax(p_head[:, 3] - p_head[:, 1], c_head[:, 3] - c_head[:, 1])
    with np.errstate(invalid="ignore"):
        close = np.hypot(px - cx, py - cy) <= JOINT_HEAD_HEIGHTS * head_h
    known = p_in & c_in & ~np.isnan(p_body).any(axis=1) & ~np.isnan(c_body).any(axis=1)
    # Converged non-face gaze (e.g. a shared storybook in a lap) takes priority
    # over body-box watching while preserving face-looking categories.
    joint = known & (~p_face) & (~c_face) & close

    cats = np.select(
        [
            p_face & c_face,
            joint,
            p_on & c_on,
            p_on,
            c_on,
            known,
        ],
        [
            "mutual_gaze",
            "joint_attention",
            "both_watching",
            "parent_watching",
            "child_watching",
            "independent",
        ],
        default="unknown",
    )
    if (p_spike | c_spike).any():
        cats = np.where(p_spike | c_spike, "unknown", cats)
    return pd.Series(cats, index=frames.index, name="gaze_category")


def absorb_blips(categories: pd.Series, frame_idx: pd.Series) -> pd.Series:
    """Relabel one-frame category changes that sit between two equal frames.

    Only consecutive frames count as neighbors, so gaps are left alone.

    Args:
        categories: Category per frame, in time order.
        frame_idx: Time-grid frame index per row.

    Returns:
        Smoothed categories.
    """
    cats = categories.to_numpy(object).copy()
    f = frame_idx.to_numpy()
    for i in range(1, len(cats) - 1):
        if (
            cats[i - 1] == cats[i + 1] != cats[i]
            and f[i] - f[i - 1] == 1
            and f[i + 1] - f[i] == 1
        ):
            cats[i] = cats[i - 1]
    return pd.Series(cats, index=categories.index, name=categories.name)


def category_shares(categories: pd.Series) -> dict[str, float]:
    """Percent of frames in each category (all categories, summing to 100)."""
    counts = categories.value_counts()
    total = max(1, len(categories))
    return {f"{c}_pct": float(counts.get(c, 0) / total * 100) for c in CATEGORIES}


def chance_shares(
    frames: pd.DataFrame,
    shift_rows: int,
    *,
    smooth: bool = True,
    depth_gate: bool = False,
    delta_z_m: float = 0.20,
    image_size: Optional[Tuple[float, float]] = None,
) -> dict[str, float]:
    """Category shares with the child's gaze shifted in time (circularly).

    Positions and boxes stay real; only the pairing between the parent's and
    the child's gaze in time is broken. Uses the same ``depth_gate`` and
    blip-absorption (``smooth``) settings as real category evaluation.

    Args:
        frames: Frame table in time order.
        shift_rows: Rows to shift the child's gaze by.
        smooth: Apply :func:`absorb_blips` when ``frame_idx`` is present.
        depth_gate: Forward 3D metric depth gating into :func:`classify_frames`.
        delta_z_m: Depth mismatch threshold in meters when ``depth_gate=True``.
        image_size: Optional ``(width, height)`` in pixels for despike checks.

    Returns:
        Category shares, as :func:`category_shares`.
    """
    if len(frames) < 2:
        return category_shares(pd.Series([], dtype=object))
    shift = shift_rows % len(frames) or len(frames) // 2
    shifted = frames.copy()
    shifted.attrs.update(frames.attrs)
    roll_cols = ["c_gx", "c_gy", "c_in"]
    for opt in ("c_gaze_z_m", "c_peak", "c_gaze_peak_value"):
        if opt in shifted.columns:
            roll_cols.append(opt)
    for col in roll_cols:
        shifted[col] = np.roll(frames[col].to_numpy(), -shift)
    cats = classify_frames(
        shifted,
        depth_gate=depth_gate,
        delta_z_m=delta_z_m,
        image_size=image_size,
    )
    if smooth and "frame_idx" in shifted.columns:
        cats = absorb_blips(cats, shifted["frame_idx"])
    return category_shares(cats)


def build_frame_table(
    gaze_df: pd.DataFrame,
    head_boxes_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    image_size: Tuple[int, int],
    parent_id: int = 0,
    child_id: int = 1,
) -> pd.DataFrame:
    """Join both people's gaze, head boxes and body boxes, one row per frame.

    Args:
        gaze_df: ``gaze_heatmap.csv`` rows (gaze point as image fractions).
        head_boxes_df: ``extract_head_bboxes`` output (normalized boxes).
        tracks_df: Tracks with pixel ``bbox_*`` columns.
        image_size: (width, height) of the frames in pixels.
        parent_id: Parent track ID.
        child_id: Child track ID.

    Returns:
        Frames where both people have a gaze estimate, in time order, with
        pixel gaze points and box tuples (``None`` when missing).
    """
    width, height = image_size
    scale = np.array([width, height, width, height], dtype=float)

    def per_track(track_id: int, prefix: str) -> pd.DataFrame:
        g = gaze_df[gaze_df["track_id"] == track_id]
        data = {
            "frame_idx": g["frame_idx"].astype(int).to_numpy(),
            "timestamp_s": g["timestamp_s"].to_numpy(float),
            f"{prefix}_gx": g["gaze_peak_x"].to_numpy(float) * width,
            f"{prefix}_gy": g["gaze_peak_y"].to_numpy(float) * height,
            f"{prefix}_in": (
                g["inout_score"].to_numpy(float)
                if "inout_score" in g
                else np.ones(len(g))
            ),
        }
        if "gaze_peak_value" in g.columns:
            data[f"{prefix}_peak"] = g["gaze_peak_value"].to_numpy(float)
        out = pd.DataFrame(data)
        heads = head_boxes_df[head_boxes_df["track_id"] == track_id]
        head_map = {
            int(r.frame_idx): tuple(
                np.array([r.head_x1, r.head_y1, r.head_x2, r.head_y2]) * scale
            )
            for r in heads.itertuples(index=False)
        }
        bodies = tracks_df[tracks_df["track_id"] == track_id]
        body_map = {
            int(r.frame_idx): (
                float(r.bbox_x1),
                float(r.bbox_y1),
                float(r.bbox_x2),
                float(r.bbox_y2),
            )
            for r in bodies.itertuples(index=False)
        }
        out[f"{prefix}_head"] = [head_map.get(f) for f in out["frame_idx"]]
        out[f"{prefix}_body"] = [body_map.get(f) for f in out["frame_idx"]]
        return out

    parent = per_track(parent_id, "p")
    child = per_track(child_id, "c").drop(columns="timestamp_s")
    frames = parent.merge(child, on="frame_idx").sort_values("frame_idx")
    frames = frames.reset_index(drop=True)
    frames.attrs["image_size"] = (float(width), float(height))
    return frames


def gaze_categories(
    frames: pd.DataFrame,
    smooth: bool = True,
    *,
    depth_gate: bool = False,
    delta_z_m: float = 0.20,
    image_size: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """Classify a frame table and absorb one-frame blips.

    Args:
        frames: Table from :func:`build_frame_table`.
        smooth: Absorb single-frame category changes.
        depth_gate: Opt-in 3D metric depth gating (see :func:`classify_frames`).
        delta_z_m: Depth mismatch threshold in meters when ``depth_gate=True``.
        image_size: Optional ``(width, height)`` in pixels for despike checks.

    Returns:
        ``frame_idx``, ``timestamp_s``, ``gaze_category`` per frame.
    """
    cats = classify_frames(
        frames,
        depth_gate=depth_gate,
        delta_z_m=delta_z_m,
        image_size=image_size,
    )
    if smooth:
        cats = absorb_blips(cats, frames["frame_idx"])
    return pd.DataFrame(
        {
            "frame_idx": frames["frame_idx"].to_numpy(),
            "timestamp_s": frames["timestamp_s"].to_numpy(),
            "gaze_category": cats.to_numpy(),
        }
    )


# Shorter shifts leave the child's gaze too close in time to the parent's for
# the chance level to mean "unrelated"; such blocks get no chance level.
MIN_CHANCE_SHIFT_S = 20.0


def chance_shift_rows(
    frames: pd.DataFrame,
    shift_s: float = CHANCE_SHIFT_S,
    *,
    frame_rate: Optional[float] = None,
) -> int:
    """Rows corresponding to ``shift_s`` (half the tracked duration if shorter).

    Uses actual tracked-frame duration (not raw wall-clock span) so sparse
    blocks with huge tracking gaps do not emit bogus chance levels. Returns 0
    when the resulting shift would be under ``MIN_CHANCE_SHIFT_S`` (i.e. under
    40 s of tracked data).
    """
    n = len(frames)
    if n < 2:
        return 0
    ts = np.sort(frames["timestamp_s"].to_numpy(dtype=float))
    ts = ts[np.isfinite(ts)]
    if ts.size < 2:
        return 0
    span = float(ts[-1] - ts[0])
    if span <= 0.0:
        return 0
    if frame_rate is not None and frame_rate > 0.0:
        dt = 1.0 / float(frame_rate)
    else:
        diffs = np.diff(ts)
        pos = diffs[diffs > 0.0]
        if pos.size == 0:
            return 0
        small = pos[pos <= 1.0]
        if small.size > 0:
            dt = float(np.median(small))
        else:
            dt = min(float(np.median(pos)), 1.0)
    tracked_s = min(span, (n - 1) * dt)
    shift = min(float(shift_s), tracked_s / 2.0)
    if shift < MIN_CHANCE_SHIFT_S:
        return 0
    per_row = dt if dt > 0.0 else 1.0
    return max(1, int(round(shift / per_row)))


def save_gaze_heatmaps(
    path: Path | str,
    heatmaps: np.ndarray | Sequence[np.ndarray],
    keys: Sequence[str],
) -> Path:
    """Save gaze heatmaps quantized as ``uint8`` + ``float16`` per-map scales.

    Uses uncompressed ``np.savez`` for fast I/O and compact per-map quantization
    (``round(hm / max(hm) * 255)`` with ``heatmap_scales`` of shape ``(N,)``).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(heatmaps, np.ndarray):
        arr = np.asarray(heatmaps, dtype=np.float32)
    elif len(heatmaps) > 0:
        arr = np.stack(heatmaps).astype(np.float32, copy=False)
    else:
        arr = np.zeros((0, 64, 64), dtype=np.float32)

    if arr.size == 0 or arr.shape[0] == 0:
        shape_tail = arr.shape[1:] if arr.ndim >= 3 else (64, 64)
        np.savez(
            out_path,
            heatmaps=np.zeros((0, *shape_tail), dtype=np.uint8),
            heatmap_scales=np.zeros((0,), dtype=np.float16),
            keys=np.asarray(list(keys)),
        )
        return out_path

    arr_pos = np.maximum(arr, np.float32(0.0))
    scales = arr_pos.max(axis=(1, 2))
    scales_f16 = np.clip(scales, 0.0, 65504.0).astype(np.float16)
    denom = np.where(scales_f16 > 0, scales_f16.astype(np.float32), np.float32(1.0))
    quant = np.rint(np.clip(arr_pos / denom[:, None, None], 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    np.savez(
        out_path,
        heatmaps=quant,
        heatmap_scales=scales_f16,
        keys=np.asarray(list(keys)),
    )
    return out_path


def load_gaze_heatmaps(path: Path | str) -> Tuple[np.ndarray, list[str]]:
    """Load ``gaze_heatmaps.npz`` (supports ``uint8+f16`` and legacy ``f16/f32``)."""
    with np.load(Path(path), allow_pickle=False) as data:
        raw = data["heatmaps"]
        keys = [str(k) for k in data["keys"]]
        if raw.dtype == np.uint8 and "heatmap_scales" in data.files:
            scales = data["heatmap_scales"].astype(np.float32)
            heatmaps = (
                raw.astype(np.float32) * (scales / np.float32(255.0))[:, None, None]
            )
        else:
            heatmaps = raw.astype(np.float32, copy=False)
    return heatmaps, keys


def prenormalize_heatmaps(heatmaps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Background-remove and L1-normalize heatmaps once in ``float32`` via ``np.partition``.

    Matches :func:`heatmap_overlap`'s per-map preprocessing (subtract median,
    clip at zero, divide by sum) vectorized across all maps in ``float32``.

    Args:
        heatmaps: Array of shape ``(N, H, W)`` (or ``(N, M)``).

    Returns:
        ``(norm_flat, valid_mask)`` where ``norm_flat`` has shape ``(N, H*W)``
        in ``float32`` and ``valid_mask`` is a ``(N,)`` boolean array.
    """
    arr = np.asarray(heatmaps, dtype=np.float32)
    if arr.size == 0 or arr.shape[0] == 0:
        m = int(np.prod(arr.shape[1:])) if arr.ndim >= 2 else 0
        return np.zeros((0, m), dtype=np.float32), np.zeros((0,), dtype=bool)
    n = arr.shape[0]
    flat = arr.reshape(n, -1)
    m = flat.shape[1]
    if m == 0:
        return np.zeros((n, 0), dtype=np.float32), np.zeros((n,), dtype=bool)
    mid = m // 2
    if m % 2 == 1:
        part = np.partition(flat, mid, axis=1)
        med = part[:, mid : mid + 1]
    else:
        part = np.partition(flat, (mid - 1, mid), axis=1)
        med = np.float32(0.5) * (part[:, mid - 1 : mid] + part[:, mid : mid + 1])
    shifted = np.maximum(flat - med, np.float32(0.0))
    sums = shifted.sum(axis=1, keepdims=True, dtype=np.float32)
    valid = (sums[:, 0] > np.float32(0.0)) & np.isfinite(sums[:, 0])
    norm = np.zeros_like(shifted, dtype=np.float32)
    if valid.any():
        norm[valid] = shifted[valid] / sums[valid]
    return norm, valid


def heatmap_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap (0..1) of two gaze heatmaps after removing their background.

    Each map has its median (diffuse background) subtracted, is clipped at
    zero and normalized to sum to 1; the score is the summed elementwise
    minimum (1 = identical gaze distributions, 0 = disjoint).
    """
    out = []
    for hm in (a, b):
        flat = np.asarray(hm, dtype=np.float32).ravel()
        m = flat.size
        if m == 0:
            return 0.0
        mid = m // 2
        if m % 2 == 1:
            med = float(np.partition(flat, mid)[mid])
        else:
            part = np.partition(flat, (mid - 1, mid))
            med = 0.5 * (float(part[mid - 1]) + float(part[mid]))
        h = np.maximum(flat - np.float32(med), np.float32(0.0))
        s = float(h.sum(dtype=np.float32))
        if not np.isfinite(s) or s <= 0.0:
            return 0.0
        out.append(h / np.float32(s))
    return float(np.minimum(out[0], out[1]).sum(dtype=np.float32))

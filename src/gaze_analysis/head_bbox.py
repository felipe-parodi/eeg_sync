"""Extract head bounding boxes from COCO keypoints for Gazelle/PaGE input."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# COCO keypoints 0-4 are head region: nose, left eye, right eye, left ear, right ear
COCO_HEAD_KEYPOINTS = ["kp_000", "kp_001", "kp_002", "kp_003", "kp_004"]

HEAD_BBOX_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "track_id",
    "head_x1",
    "head_y1",
    "head_x2",
    "head_y2",
    "head_source",
]

# Minimum number of high-confidence head keypoints to compute bbox from keypoints
_MIN_HEAD_KP = 2

# Padding as a fraction of the max(width, height) of the keypoint extent
_PADDING_FRAC = 0.20

# Fallback: use the top N% of the body bounding box as the head region
_BODY_BBOX_HEAD_FRAC = 0.30

# Minimum head keypoint confidence for inclusion
_DEFAULT_KP_CONF = 0.3


def _head_bbox_from_keypoints(
    head_kps: pd.DataFrame,
    conf_threshold: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    """Compute a normalized head bbox from high-confidence head keypoints.

    Args:
        head_kps: Rows from pose_3d filtered to head keypoints for one person
            in one frame.
        conf_threshold: Minimum keypoint confidence for inclusion.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.

    Returns:
        (x1, y1, x2, y2) normalized to [0, 1], or None if too few valid
        keypoints pass the confidence threshold or the clamped box is empty.
    """
    if image_width <= 0 or image_height <= 0 or head_kps.empty:
        return None
    xs = head_kps["x_m"].to_numpy(dtype=float)
    ys = head_kps["y_m"].to_numpy(dtype=float)
    confs = head_kps["keypoint_confidence"].to_numpy(dtype=float)
    valid = (confs >= conf_threshold) & np.isfinite(xs) & np.isfinite(ys)
    if int(valid.sum()) < _MIN_HEAD_KP:
        return None

    xs = xs[valid]
    ys = ys[valid]
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())

    width = x_max - x_min
    height = y_max - y_min
    pad = _PADDING_FRAC * max(width, height, 1.0)

    x1 = float(np.clip((x_min - pad) / image_width, 0.0, 1.0))
    y1 = float(np.clip((y_min - pad) / image_height, 0.0, 1.0))
    x2 = float(np.clip((x_max + pad) / image_width, 0.0, 1.0))
    y2 = float(np.clip((y_max + pad) / image_height, 0.0, 1.0))

    if not (
        np.isfinite(x1)
        and np.isfinite(y1)
        and np.isfinite(x2)
        and np.isfinite(y2)
        and x2 > x1
        and y2 > y1
    ):
        return None

    return (x1, y1, x2, y2)


def _head_bbox_from_body_bbox(
    track_row: pd.Series,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    """Derive a center-narrowed head bbox from the top fraction of the body box.

    Uses the top ``_BODY_BBOX_HEAD_FRAC`` of the body height and narrows width
    around the horizontal center to at most ``head_height`` so outstretched
    arms do not produce ultra-wide head crops.

    Args:
        track_row: A single row from tracks_2d with bbox_x1..bbox_y2.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.

    Returns:
        (x1, y1, x2, y2) normalized to [0, 1], or None when the body box is
        non-finite, degenerate, or outside the frame.
    """
    if image_width <= 0 or image_height <= 0:
        return None
    bx1 = float(track_row["bbox_x1"])
    by1 = float(track_row["bbox_y1"])
    bx2 = float(track_row["bbox_x2"])
    by2 = float(track_row["bbox_y2"])
    if not (
        np.isfinite(bx1) and np.isfinite(by1) and np.isfinite(bx2) and np.isfinite(by2)
    ):
        return None

    body_width = bx2 - bx1
    body_height = by2 - by1
    if body_width <= 0.0 or body_height <= 0.0:
        return None

    head_height = _BODY_BBOX_HEAD_FRAC * body_height
    head_width = min(body_width, head_height)
    cx = 0.5 * (bx1 + bx2)

    x1 = float(np.clip((cx - 0.5 * head_width) / image_width, 0.0, 1.0))
    y1 = float(np.clip(by1 / image_height, 0.0, 1.0))
    x2 = float(np.clip((cx + 0.5 * head_width) / image_width, 0.0, 1.0))
    y2 = float(np.clip((by1 + head_height) / image_height, 0.0, 1.0))

    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def match_detected_heads_to_tracks(
    tracks_df: pd.DataFrame,
    heads_by_frame: Mapping[int, np.ndarray],
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> dict[tuple[int, int], tuple[float, float, float, float]]:
    """Match per-frame external head detections (e.g. Awiros) 1-to-1 to tracked people.

    Args:
        tracks_df: ``tracks_2d`` DataFrame with ``frame_idx``, ``track_id``,
            and pixel ``bbox_x1..bbox_y2``.
        heads_by_frame: Mapping ``frame_idx -> (M, 4)`` ``xyxy`` pixel head boxes.
        image_width: Optional frame width; if both width and height are provided,
            returned boxes are normalized to ``[0, 1]``. Otherwise returned in pixels.
        image_height: Optional frame height for normalization.

    Returns:
        Dict ``(frame_idx, track_id) -> (x1, y1, x2, y2)`` ready to pass as
        ``head_boxes`` to :func:`extract_head_bboxes`.
    """
    matched: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    if tracks_df.empty or not heads_by_frame:
        return matched

    normalize = image_width is not None and image_height is not None
    for frame_idx, group in tracks_df.groupby("frame_idx", sort=False):
        f_int = int(frame_idx)
        h_raw = heads_by_frame.get(f_int)
        if h_raw is None or len(h_raw) == 0:
            continue
        hb = np.asarray(h_raw, dtype=np.float64).reshape(-1, 4)
        pb = group[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(float)
        tids = group["track_id"].to_numpy(int)

        cost = np.full((len(hb), len(pb)), 1e3, dtype=np.float64)
        for i, h_box in enumerate(hb):
            hcx = 0.5 * (h_box[0] + h_box[2])
            hcy = 0.5 * (h_box[1] + h_box[3])
            for j, p_box in enumerate(pb):
                pw = max(1.0, p_box[2] - p_box[0])
                ph = max(1.0, p_box[3] - p_box[1])
                in_x = (p_box[0] - 0.15 * pw) <= hcx <= (p_box[2] + 0.15 * pw)
                in_y = (p_box[1] - 0.20 * ph) <= hcy <= (p_box[1] + 0.70 * ph)
                if in_x and in_y:
                    top_dist = abs(h_box[1] - p_box[1]) / ph
                    ctr_dist = abs(hcx - 0.5 * (p_box[0] + p_box[2])) / pw
                    cost[i, j] = top_dist + 0.25 * ctr_dist

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] >= 100.0:
                continue
            hx1, hy1, hx2, hy2 = (float(v) for v in hb[r])
            if normalize:
                hx1 = max(0.0, min(1.0, hx1 / float(image_width)))
                hy1 = max(0.0, min(1.0, hy1 / float(image_height)))
                hx2 = max(0.0, min(1.0, hx2 / float(image_width)))
                hy2 = max(0.0, min(1.0, hy2 / float(image_height)))
            if hx2 > hx1 and hy2 > hy1:
                matched[(f_int, int(tids[c]))] = (hx1, hy1, hx2, hy2)
    return matched


def _parse_head_boxes_override(
    head_boxes: Mapping[tuple[int, int], Sequence[float]] | pd.DataFrame | None,
    image_width: int,
    image_height: int,
    *,
    normalized: bool | None = None,
    default_source: str = "awiros_head",
) -> dict[tuple[int, int], tuple[tuple[float, float, float, float], str]]:
    """Normalize an opt-in external ``head_boxes`` override into ``(frame, track) -> (norm_box, source)``."""
    if head_boxes is None:
        return {}

    raw_items: list[tuple[int, int, tuple[float, float, float, float], str]] = []
    if isinstance(head_boxes, pd.DataFrame):
        if head_boxes.empty:
            return {}
        if {"head_x1", "head_y1", "head_x2", "head_y2"}.issubset(head_boxes.columns):
            cols = ("head_x1", "head_y1", "head_x2", "head_y2")
            inferred_norm = True
        elif {"bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}.issubset(head_boxes.columns):
            cols = ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")
            inferred_norm = False
        elif {"x1", "y1", "x2", "y2"}.issubset(head_boxes.columns):
            cols = ("x1", "y1", "x2", "y2")
            inferred_norm = False
        else:
            raise ValueError(
                "head_boxes DataFrame must contain head_x1..head_y2, bbox_x1..bbox_y2, or x1..y2."
            )
        has_src = "head_source" in head_boxes.columns
        for row in head_boxes.itertuples(index=False):
            coords = tuple(float(getattr(row, c)) for c in cols)
            src = str(getattr(row, "head_source")) if has_src else default_source
            raw_items.append((int(row.frame_idx), int(row.track_id), coords, src))
    else:
        inferred_norm = None
        for (f_idx, tid), box in head_boxes.items():
            if box is None or len(box) != 4:
                continue
            coords = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            raw_items.append((int(f_idx), int(tid), coords, default_source))

    if not raw_items:
        return {}

    if normalized is None:
        if inferred_norm is not None:
            is_norm = inferred_norm
        else:
            max_coord = max(max(c) for _, _, c, _ in raw_items)
            is_norm = max_coord <= 1.0 + 1e-6
    else:
        is_norm = bool(normalized)

    parsed: dict[tuple[int, int], tuple[tuple[float, float, float, float], str]] = {}
    for f_idx, tid, (x1, y1, x2, y2), src in raw_items:
        if not np.isfinite([x1, y1, x2, y2]).all():
            continue
        if not is_norm:
            x1 /= float(image_width)
            y1 /= float(image_height)
            x2 /= float(image_width)
            y2 /= float(image_height)
        nx1 = max(0.0, min(1.0, x1))
        ny1 = max(0.0, min(1.0, y1))
        nx2 = max(0.0, min(1.0, x2))
        ny2 = max(0.0, min(1.0, y2))
        if nx2 > nx1 and ny2 > ny1:
            parsed[(f_idx, tid)] = ((nx1, ny1, nx2, ny2), src)
    return parsed


def extract_head_bboxes(
    pose_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    image_width: int = 854,
    image_height: int = 480,
    kp_conf_threshold: float = _DEFAULT_KP_CONF,
    head_boxes: Mapping[tuple[int, int], Sequence[float]] | pd.DataFrame | None = None,
    head_boxes_normalized: bool | None = None,
) -> pd.DataFrame:
    """Extract normalized head bounding boxes for every person in every frame.

    Opt-in override: when ``head_boxes`` is supplied (e.g. Awiros full-head
    detections keyed by ``(frame_idx, track_id)`` or a DataFrame), uses the
    detected full-head box first (``head_source="awiros_head"``) and falls back
    cleanly to the 5-keypoint path and body-bbox fallback whenever missing.

    Primary path: uses COCO head keypoints (kp_000-kp_004) when at least 2
    finite keypoints pass the confidence threshold. Adds 20% padding around
    the keypoint extent and clamps both sides to [0, 1].

    Fallback: if too few valid head keypoints are available, uses a
    center-narrowed box in the top 30% of the person's body bounding box from
    ``tracks_df``.

    All coordinates are normalized to [0, 1] for Gazelle/PaGE input.

    Args:
        pose_df: DataFrame with pose_3d schema (frame_idx, track_id,
            keypoint_name, x_m, y_m, keypoint_confidence, ...).
        tracks_df: DataFrame with tracks_2d schema (frame_idx, track_id,
            bbox_x1, bbox_y1, bbox_x2, bbox_y2, ...).
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.
        kp_conf_threshold: Minimum keypoint confidence for head keypoints.
        head_boxes: Optional external head box override mapping
            ``(frame_idx, track_id) -> (x1, y1, x2, y2)`` or DataFrame.
        head_boxes_normalized: Explicit coordinate convention for ``head_boxes``
            (``True`` = ``[0, 1]``, ``False`` = pixels, ``None`` = auto-detect).

    Returns:
        DataFrame with columns: frame_idx, timestamp_s, track_id,
        head_x1, head_y1, head_x2, head_y2, head_source.
    """
    if pose_df.empty or image_width <= 0 or image_height <= 0:
        return pd.DataFrame(columns=HEAD_BBOX_COLUMNS)

    # Preserve first-seen (frame_idx, track_id) order and timestamps.
    base = (
        pose_df.drop_duplicates(subset=["frame_idx", "track_id"], keep="first")[
            ["frame_idx", "timestamp_s", "track_id"]
        ]
        .reset_index(drop=True)
        .copy()
    )
    base["_order"] = np.arange(len(base), dtype=int)
    base["timestamp_s"] = base["timestamp_s"].astype(float)

    overrides = _parse_head_boxes_override(
        head_boxes, image_width, image_height, normalized=head_boxes_normalized
    )
    ov_rows = pd.DataFrame(columns=[*HEAD_BBOX_COLUMNS, "_order"])
    if overrides:
        ov_records = [
            {
                "frame_idx": f_idx,
                "track_id": tid,
                "head_x1": box[0],
                "head_y1": box[1],
                "head_x2": box[2],
                "head_y2": box[3],
                "head_source": src,
            }
            for (f_idx, tid), (box, src) in overrides.items()
        ]
        ov_df = pd.DataFrame(ov_records)
        ov_rows = base.merge(ov_df, on=["frame_idx", "track_id"], how="inner")[
            [*HEAD_BBOX_COLUMNS, "_order"]
        ]

    if ov_rows.empty:
        base_unmatched = base
    else:
        ov_orders = set(ov_rows["_order"].tolist())
        base_unmatched = base[~base["_order"].isin(ov_orders)]

    # Vectorized keypoint head boxes for non-overridden pairs.
    xs_all = pose_df["x_m"].to_numpy(dtype=float)
    ys_all = pose_df["y_m"].to_numpy(dtype=float)
    confs_all = pose_df["keypoint_confidence"].to_numpy(dtype=float)
    kp_mask = (
        pose_df["keypoint_name"].isin(COCO_HEAD_KEYPOINTS).to_numpy()
        & (confs_all >= kp_conf_threshold)
        & np.isfinite(xs_all)
        & np.isfinite(ys_all)
    )
    kp_rows = pd.DataFrame(columns=[*HEAD_BBOX_COLUMNS, "_order"])
    if kp_mask.any() and not base_unmatched.empty:
        good_kps = pose_df.loc[kp_mask, ["frame_idx", "track_id", "x_m", "y_m"]].copy()
        good_kps["x_m"] = good_kps["x_m"].astype(float)
        good_kps["y_m"] = good_kps["y_m"].astype(float)
        kp_agg = (
            good_kps.groupby(["frame_idx", "track_id"], sort=False)
            .agg(
                kp_count=("x_m", "size"),
                x_min=("x_m", "min"),
                x_max=("x_m", "max"),
                y_min=("y_m", "min"),
                y_max=("y_m", "max"),
            )
            .reset_index()
        )
        kp_agg = kp_agg[kp_agg["kp_count"] >= _MIN_HEAD_KP]
        if not kp_agg.empty:
            w = kp_agg["x_max"].to_numpy(dtype=float) - kp_agg["x_min"].to_numpy(
                dtype=float
            )
            h = kp_agg["y_max"].to_numpy(dtype=float) - kp_agg["y_min"].to_numpy(
                dtype=float
            )
            pad = _PADDING_FRAC * np.maximum(np.maximum(w, h), 1.0)
            hx1 = np.clip(
                (kp_agg["x_min"].to_numpy(dtype=float) - pad) / image_width, 0.0, 1.0
            )
            hy1 = np.clip(
                (kp_agg["y_min"].to_numpy(dtype=float) - pad) / image_height, 0.0, 1.0
            )
            hx2 = np.clip(
                (kp_agg["x_max"].to_numpy(dtype=float) + pad) / image_width, 0.0, 1.0
            )
            hy2 = np.clip(
                (kp_agg["y_max"].to_numpy(dtype=float) + pad) / image_height, 0.0, 1.0
            )
            valid_kp = (
                np.isfinite(hx1)
                & np.isfinite(hy1)
                & np.isfinite(hx2)
                & np.isfinite(hy2)
                & (hx2 > hx1)
                & (hy2 > hy1)
            )
            if valid_kp.any():
                kp_valid = kp_agg.loc[valid_kp, ["frame_idx", "track_id"]].copy()
                kp_valid["head_x1"] = hx1[valid_kp]
                kp_valid["head_y1"] = hy1[valid_kp]
                kp_valid["head_x2"] = hx2[valid_kp]
                kp_valid["head_y2"] = hy2[valid_kp]
                kp_valid["head_source"] = "keypoints"
                kp_rows = base_unmatched.merge(
                    kp_valid, on=["frame_idx", "track_id"], how="inner"
                )[[*HEAD_BBOX_COLUMNS, "_order"]]

    # Vectorized body-bbox fallback for remaining (frame_idx, track_id) pairs.
    if kp_rows.empty:
        remaining = base_unmatched
    else:
        matched_orders = set(kp_rows["_order"].tolist())
        remaining = base_unmatched[~base_unmatched["_order"].isin(matched_orders)]

    fb_rows = pd.DataFrame(columns=[*HEAD_BBOX_COLUMNS, "_order"])
    if not remaining.empty and not tracks_df.empty:
        track_cols = [
            "frame_idx",
            "track_id",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
        ]
        if set(track_cols) <= set(tracks_df.columns):
            dedup_tracks = tracks_df.drop_duplicates(
                subset=["frame_idx", "track_id"], keep="first"
            )[track_cols]
            fb = remaining.merge(
                dedup_tracks, on=["frame_idx", "track_id"], how="inner"
            )
            if not fb.empty:
                bx1 = fb["bbox_x1"].to_numpy(dtype=float)
                by1 = fb["bbox_y1"].to_numpy(dtype=float)
                bx2 = fb["bbox_x2"].to_numpy(dtype=float)
                by2 = fb["bbox_y2"].to_numpy(dtype=float)
                finite = (
                    np.isfinite(bx1)
                    & np.isfinite(by1)
                    & np.isfinite(bx2)
                    & np.isfinite(by2)
                )
                body_w = bx2 - bx1
                body_h = by2 - by1
                valid_body = finite & (body_w > 0.0) & (body_h > 0.0)
                head_h = _BODY_BBOX_HEAD_FRAC * body_h
                head_w = np.minimum(body_w, head_h)
                cx = 0.5 * (bx1 + bx2)
                hx1 = np.clip((cx - 0.5 * head_w) / image_width, 0.0, 1.0)
                hy1 = np.clip(by1 / image_height, 0.0, 1.0)
                hx2 = np.clip((cx + 0.5 * head_w) / image_width, 0.0, 1.0)
                hy2 = np.clip((by1 + head_h) / image_height, 0.0, 1.0)
                valid_fb = valid_body & (hx2 > hx1) & (hy2 > hy1)
                if valid_fb.any():
                    fb_valid = fb.loc[
                        valid_fb, ["frame_idx", "timestamp_s", "track_id", "_order"]
                    ].copy()
                    fb_valid["head_x1"] = hx1[valid_fb]
                    fb_valid["head_y1"] = hy1[valid_fb]
                    fb_valid["head_x2"] = hx2[valid_fb]
                    fb_valid["head_y2"] = hy2[valid_fb]
                    fb_valid["head_source"] = "body_bbox_fallback"
                    fb_rows = fb_valid[[*HEAD_BBOX_COLUMNS, "_order"]]

    parts = [df for df in (ov_rows, kp_rows, fb_rows) if not df.empty]
    if not parts:
        return pd.DataFrame(columns=HEAD_BBOX_COLUMNS)

    combined = (
        pd.concat(parts, ignore_index=True)
        .sort_values("_order", kind="mergesort")
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    return combined[HEAD_BBOX_COLUMNS]

"""Extract head bounding boxes from COCO keypoints for Gazelle input."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import List

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# COCO keypoints 0-4 are head region: nose, left eye, right eye, left ear, right ear
COCO_HEAD_KEYPOINTS = ["kp_000", "kp_001", "kp_002", "kp_003", "kp_004"]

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
        (x1, y1, x2, y2) normalized to [0, 1], or None if too few keypoints
        pass the confidence threshold.
    """
    good = head_kps[head_kps["keypoint_confidence"] >= conf_threshold]
    if len(good) < _MIN_HEAD_KP:
        return None

    xs = good["x_m"].values.astype(float)
    ys = good["y_m"].values.astype(float)

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())

    width = x_max - x_min
    height = y_max - y_min
    pad = _PADDING_FRAC * max(width, height, 1.0)

    x1 = max(0.0, (x_min - pad) / image_width)
    y1 = max(0.0, (y_min - pad) / image_height)
    x2 = min(1.0, (x_max + pad) / image_width)
    y2 = min(1.0, (y_max + pad) / image_height)

    return (x1, y1, x2, y2)


def _head_bbox_from_body_bbox(
    track_row: pd.Series,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Derive a head bbox from the top fraction of the body bounding box.

    Args:
        track_row: A single row from tracks_2d with bbox_x1..bbox_y2.
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.

    Returns:
        (x1, y1, x2, y2) normalized to [0, 1].
    """
    bx1 = float(track_row["bbox_x1"])
    by1 = float(track_row["bbox_y1"])
    bx2 = float(track_row["bbox_x2"])
    by2 = float(track_row["bbox_y2"])

    body_height = by2 - by1
    head_y2 = by1 + _BODY_BBOX_HEAD_FRAC * body_height

    x1 = max(0.0, bx1 / image_width)
    y1 = max(0.0, by1 / image_height)
    x2 = min(1.0, bx2 / image_width)
    y2 = min(1.0, head_y2 / image_height)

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
    pass the confidence threshold. Adds 20% padding around the keypoint extent.

    Fallback: if too few head keypoints are confident, uses the top 30% of the
    person's body bounding box from tracks_2d.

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
    if pose_df.empty:
        return pd.DataFrame(
            columns=[
                "frame_idx",
                "timestamp_s",
                "track_id",
                "head_x1",
                "head_y1",
                "head_x2",
                "head_y2",
                "head_source",
            ]
        )

    overrides = _parse_head_boxes_override(
        head_boxes, image_width, image_height, normalized=head_boxes_normalized
    )
    rows: List[dict] = []

    for (frame_idx, track_id), group in pose_df.groupby(
        ["frame_idx", "track_id"], sort=False
    ):
        timestamp_s = float(group["timestamp_s"].iloc[0])
        override = overrides.get((int(frame_idx), int(track_id)))
        if override is not None:
            bbox, source = override
        else:
            head_kps = group[group["keypoint_name"].isin(COCO_HEAD_KEYPOINTS)]
            bbox = _head_bbox_from_keypoints(
                head_kps, kp_conf_threshold, image_width, image_height
            )
            source = "keypoints"

            if bbox is None:
                # Fallback to body bbox
                track_match = tracks_df[
                    (tracks_df["frame_idx"] == frame_idx)
                    & (tracks_df["track_id"] == track_id)
                ]
                if track_match.empty:
                    continue
                bbox = _head_bbox_from_body_bbox(
                    track_match.iloc[0], image_width, image_height
                )
                source = "body_bbox_fallback"

        rows.append(
            {
                "frame_idx": frame_idx,
                "timestamp_s": timestamp_s,
                "track_id": track_id,
                "head_x1": bbox[0],
                "head_y1": bbox[1],
                "head_x2": bbox[2],
                "head_y2": bbox[3],
                "head_source": source,
            }
        )

    return pd.DataFrame(rows)

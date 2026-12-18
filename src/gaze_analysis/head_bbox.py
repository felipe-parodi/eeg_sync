"""Extract normalized head bounding boxes from COCO keypoints or body boxes."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
_MIN_HEAD_KP = 2
_PADDING_FRAC = 0.20
_BODY_BBOX_HEAD_FRAC = 0.30
_BODY_BBOX_HEAD_WIDTH_FRAC = 0.35
_DEFAULT_KP_CONF = 0.3


def _build_box_df(
    base: pd.DataFrame,
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    width: int,
    height: int,
    source: str,
    extra_valid: np.ndarray | None = None,
) -> pd.DataFrame | None:
    finite = np.isfinite(x1) & np.isfinite(y1) & np.isfinite(x2) & np.isfinite(y2)
    nx1, ny1 = np.clip(x1 / width, 0.0, 1.0), np.clip(y1 / height, 0.0, 1.0)
    nx2, ny2 = np.clip(x2 / width, 0.0, 1.0), np.clip(y2 / height, 0.0, 1.0)
    valid = finite & (nx2 > nx1) & (ny2 > ny1)
    if extra_valid is not None:
        valid &= extra_valid
    if not valid.any():
        return None
    df = base.loc[valid, ["frame_idx", "track_id"]].copy()
    df["head_x1"], df["head_y1"] = nx1[valid], ny1[valid]
    df["head_x2"], df["head_y2"] = nx2[valid], ny2[valid]
    df["head_source"] = source
    return df


def extract_head_bboxes(
    pose_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    image_width: int = 854,
    image_height: int = 480,
    kp_conf_threshold: float = _DEFAULT_KP_CONF,
) -> pd.DataFrame:
    """Extract normalized ``[0, 1]`` head boxes for every person and frame."""
    if pose_df.empty:
        return pd.DataFrame(columns=HEAD_BBOX_COLUMNS)

    keys = pose_df.drop_duplicates(["frame_idx", "track_id"])[
        ["frame_idx", "track_id", "timestamp_s"]
    ].reset_index(drop=True)
    keys["_order"] = np.arange(len(keys))

    xv, yv = pose_df["x_m"].to_numpy(float), pose_df["y_m"].to_numpy(float)
    good = (
        pose_df["keypoint_name"].isin(COCO_HEAD_KEYPOINTS).to_numpy()
        & (pose_df["keypoint_confidence"].to_numpy(float) >= kp_conf_threshold)
        & np.isfinite(xv)
        & np.isfinite(yv)
    )
    parts: list[pd.DataFrame] = []
    if good.any():
        agg = (
            pose_df.loc[good, ["frame_idx", "track_id", "x_m", "y_m"]]
            .groupby(["frame_idx", "track_id"], sort=False)
            .agg(
                n=("x_m", "size"),
                x0=("x_m", "min"),
                x1=("x_m", "max"),
                y0=("y_m", "min"),
                y1=("y_m", "max"),
            )
            .reset_index()
        )
        agg = agg[agg["n"] >= _MIN_HEAD_KP]
        if not agg.empty:
            x0, x1 = agg["x0"].to_numpy(float), agg["x1"].to_numpy(float)
            y0, y1 = agg["y0"].to_numpy(float), agg["y1"].to_numpy(float)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            half = (
                0.5
                * np.maximum.reduce([x1 - x0, y1 - y0, np.ones(len(agg))])
                * (1.0 + 2.0 * _PADDING_FRAC)
            )
            kp_df = _build_box_df(
                agg,
                cx - half,
                cy - half,
                cx + half,
                cy + half,
                image_width,
                image_height,
                "keypoints",
            )
            if kp_df is not None:
                parts.append(kp_df)

    missing = keys[["frame_idx", "track_id"]]
    if parts:
        hit = parts[0][["frame_idx", "track_id"]].assign(_hit=True)
        m = keys.merge(hit, on=["frame_idx", "track_id"], how="left")
        missing = m[m["_hit"].isna()][["frame_idx", "track_id"]]

    if not missing.empty and not tracks_df.empty:
        tr = tracks_df.drop_duplicates(["frame_idx", "track_id"])[
            ["frame_idx", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
        ]
        fb = missing.merge(tr, on=["frame_idx", "track_id"], how="inner")
        if not fb.empty:
            bx1, by1 = fb["bbox_x1"].to_numpy(float), fb["bbox_y1"].to_numpy(float)
            bx2, by2 = fb["bbox_x2"].to_numpy(float), fb["bbox_y2"].to_numpy(float)
            bw, bh, bcx = bx2 - bx1, by2 - by1, 0.5 * (bx1 + bx2)
            hw = 0.5 * np.minimum(bw, _BODY_BBOX_HEAD_WIDTH_FRAC * bh)
            fb_df = _build_box_df(
                fb,
                bcx - hw,
                by1,
                bcx + hw,
                by1 + _BODY_BBOX_HEAD_FRAC * bh,
                image_width,
                image_height,
                "body_bbox_fallback",
                (bw > 0) & (bh > 0),
            )
            if fb_df is not None:
                parts.append(fb_df)

    if not parts:
        return pd.DataFrame(columns=HEAD_BBOX_COLUMNS)
    out = keys.merge(
        pd.concat(parts, ignore_index=True), on=["frame_idx", "track_id"], how="inner"
    )
    return out.sort_values("_order", kind="mergesort")[HEAD_BBOX_COLUMNS].reset_index(
        drop=True
    )

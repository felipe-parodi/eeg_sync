"""Canonical box geometry, class-agnostic NMS, and post-pose OKS dedup."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .coco import OKS_SIGMAS


def box_iou_ioa(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Return ``(IoU, IoA)`` where IoA is intersection over area of box ``a``."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return (inter / union if union > 0.0 else 0.0), (
        inter / area_a if area_a > 0.0 else 0.0
    )


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes."""
    return box_iou_ioa(a, b)[0]


def clean_detection_boxes(
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    iou_thr: float = 0.6,
    ioa_thr: Optional[float] = None,
) -> List[int]:
    """Greedy class-agnostic NMS by IoU (and optional containment ``ioa_thr``).

    Raw containment suppression is disabled by default (``ioa_thr=None``) so
    children sitting on a parent's lap survive into pose estimation for
    post-pose OKS deduplication.
    """
    boxes_xyxy = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    confs = np.asarray(confs, dtype=float).reshape(-1)
    kept: List[int] = []
    for idx in (int(i) for i in np.argsort(confs)[::-1]):
        if any(
            (iou := box_iou_ioa(boxes_xyxy[idx], boxes_xyxy[k]))[0] > iou_thr
            or (ioa_thr is not None and iou[1] > ioa_thr)
            for k in kept
        ):
            continue
        kept.append(idx)
    return kept


def keypoint_oks(
    a: Dict[str, Any], b: Dict[str, Any], conf_floor: float = 0.2
) -> float:
    """Compute COCO OKS between two posed persons over mutually confident joints."""
    bx, by = a["bbox_xyxy"], b["bbox_xyxy"]
    area = max(
        (bx[2] - bx[0]) * (bx[3] - bx[1]), (by[2] - by[0]) * (by[3] - by[1]), 1.0
    )
    scores = [
        math.exp(
            -((ka[0] - kb[0]) ** 2 + (ka[1] - kb[1]) ** 2)
            / (2.0 * area * (2.0 * sig) ** 2)
        )
        for ka, kb, sig in zip(a["keypoints"], b["keypoints"], OKS_SIGMAS)
        if ka[2] >= conf_floor and kb[2] >= conf_floor
    ]
    return sum(scores) / len(scores) if scores else 0.0


def dedup_persons_oks(
    persons: List[Dict[str, Any]], oks_thr: float = 0.7, conf_floor: float = 0.2
) -> List[Dict[str, Any]]:
    """Drop overlapping duplicate skeletons by post-pose OKS (keeps lap-sitters)."""
    order = sorted(
        range(len(persons)), key=lambda i: persons[i]["box_conf"], reverse=True
    )
    kept: List[int] = []
    for idx in order:
        p = persons[idx]
        xs = [k[0] for k in p["keypoints"] if k[2] >= conf_floor]
        ys = [k[1] for k in p["keypoints"] if k[2] >= conf_floor]
        spread = (max(xs) - min(xs) + max(ys) - min(ys)) if len(xs) >= 2 else 0.0
        if spread > 1e-3 and any(
            box_iou(p["bbox_xyxy"], persons[k]["bbox_xyxy"]) > 0.0
            and keypoint_oks(p, persons[k], conf_floor) >= oks_thr
            for k in kept
        ):
            continue
        kept.append(idx)
    return [persons[i] for i in kept]

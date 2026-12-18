"""Geometric sanity cleaning for top-down and fused keypoints."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from math import hypot
from typing import Any, Dict, List, Optional, Tuple

from .boxes import box_iou

HEAD_KEYPOINTS = {0, 1, 2, 3, 4}
TORSO_KEYPOINTS = (5, 6, 11, 12)
SYMMETRIC_SEGMENTS = (
    ((5, 7), (6, 8)),
    ((7, 9), (8, 10)),
    ((11, 13), (12, 14)),
    ((13, 15), (14, 16)),
)


@dataclass
class CleanConfig:
    """Thresholds for geometric keypoint cleaning."""

    conf_floor: float = 0.2
    head_max_ratio: float = 2.2
    overlap_frac: float = 0.12
    tighten_margin: float = 0.12
    min_box_px: float = 10.0
    offimage_margin_frac: float = 0.02
    max_asym_ratio: float = 3.0
    nms_overlap_frac: float = 0.1
    nms_sim_thresh: float = 0.6
    nms_box_iou: float = 0.8
    tighten_boxes: bool = False


def body_scale_and_center(
    keypoints: List[List[float]], conf_floor: float
) -> Tuple[Optional[float], Optional[Tuple[float, float]]]:
    """Return a robust body scale (px) and torso center for a person."""
    pres = {k: (p[0], p[1]) for k, p in enumerate(keypoints) if p[2] >= conf_floor}
    scales = [
        hypot(pres[a][0] - pres[b][0], pres[a][1] - pres[b][1])
        for a, b in ((5, 6), (11, 12))
        if a in pres and b in pres
    ]
    if all(k in pres for k in TORSO_KEYPOINTS):
        sm = ((pres[5][0] + pres[6][0]) / 2, (pres[5][1] + pres[6][1]) / 2)
        hm = ((pres[11][0] + pres[12][0]) / 2, (pres[11][1] + pres[12][1]) / 2)
        scales.append(hypot(sm[0] - hm[0], sm[1] - hm[1]))
    pts = [pres[k] for k in TORSO_KEYPOINTS if k in pres] or list(pres.values())
    ctr = (
        (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
        if pts
        else None
    )
    return (max(scales) if scales else None), ctr


def _robust_scale(
    person: Dict[str, Any], cfg: CleanConfig
) -> Tuple[float, Optional[Tuple[float, float]]]:
    measured, ctr = body_scale_and_center(person["keypoints"], cfg.conf_floor)
    b = person["bbox_xyxy"]
    return max(measured or 0.0, 0.5 * hypot(b[2] - b[0], b[3] - b[1])), ctr


def demote_offbody_keypoints(
    person: Dict[str, Any], cfg: CleanConfig
) -> Dict[str, Any]:
    """Demote HEAD keypoints implausibly far from the person's body center."""
    p = copy.deepcopy(person)
    scale, ctr = _robust_scale(p, cfg)
    if ctr is None or scale <= 0:
        return p
    for k in HEAD_KEYPOINTS:
        kp = p["keypoints"][k]
        if (
            kp[2] >= cfg.conf_floor
            and hypot(kp[0] - ctr[0], kp[1] - ctr[1]) / scale > cfg.head_max_ratio
        ):
            p["keypoints"][k] = [0.0, 0.0, 0.0]
    return p


def resolve_cross_instance_conflicts(
    persons: List[Dict[str, Any]], cfg: CleanConfig
) -> List[Dict[str, Any]]:
    """Demote shared HEAD keypoints, keeping the scale-normalized nearer owner."""
    ps = [copy.deepcopy(p) for p in persons]
    meta = [_robust_scale(p, cfg) for p in ps]
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            si, ci = meta[i]
            sj, cj = meta[j]
            if not si or not sj or ci is None or cj is None:
                continue
            tol = cfg.overlap_frac * max(si, sj)
            for k in sorted(HEAD_KEYPOINTS):
                ki, kj = ps[i]["keypoints"][k], ps[j]["keypoints"][k]
                if ki[2] < cfg.conf_floor or kj[2] < cfg.conf_floor:
                    continue
                if hypot(ki[0] - kj[0], ki[1] - kj[1]) > tol:
                    continue
                mx, my = (ki[0] + kj[0]) / 2, (ki[1] + kj[1]) / 2
                di = hypot(mx - ci[0], my - ci[1]) / si
                dj = hypot(mx - cj[0], my - cj[1]) / sj
                ps[j if di <= dj else i]["keypoints"][k] = [0.0, 0.0, 0.0]
    return ps


def demote_offimage_keypoints(
    person: Dict[str, Any], image_w: int, image_h: int, cfg: CleanConfig
) -> Dict[str, Any]:
    """Demote keypoints that fall outside the image frame plus margin."""
    p = copy.deepcopy(person)
    mx, my = cfg.offimage_margin_frac * image_w, cfg.offimage_margin_frac * image_h
    for k, kp in enumerate(p["keypoints"]):
        if kp[2] >= cfg.conf_floor and not (
            -mx <= kp[0] <= image_w + mx and -my <= kp[1] <= image_h + my
        ):
            p["keypoints"][k] = [0.0, 0.0, 0.0]
    return p


def demote_asymmetric_limbs(person: Dict[str, Any], cfg: CleanConfig) -> Dict[str, Any]:
    """Demote a distal joint when its limb segment is implausibly longer than its mirror."""
    p = copy.deepcopy(person)
    kp = p["keypoints"]
    for (lp, ld), (rp, rd) in SYMMETRIC_SEGMENTS:
        if min(kp[lp][2], kp[ld][2], kp[rp][2], kp[rd][2]) < cfg.conf_floor:
            continue
        ll = hypot(kp[lp][0] - kp[ld][0], kp[lp][1] - kp[ld][1])
        rl = hypot(kp[rp][0] - kp[rd][0], kp[rp][1] - kp[rd][1])
        lo, hi = min(ll, rl), max(ll, rl)
        if lo > 1e-6 and hi / lo > cfg.max_asym_ratio:
            kp[ld if ll >= rl else rd] = [0.0, 0.0, 0.0]
    return p


def _pose_similarity(a: Dict[str, Any], b: Dict[str, Any], cfg: CleanConfig) -> float:
    sa = body_scale_and_center(a["keypoints"], cfg.conf_floor)[0] or 0.0
    sb = body_scale_and_center(b["keypoints"], cfg.conf_floor)[0] or 0.0
    scale = max(sa, sb)
    if scale <= 0:
        return 0.0
    tol = cfg.nms_overlap_frac * scale
    pairs = [
        (ka, kb)
        for ka, kb in zip(a["keypoints"], b["keypoints"])
        if ka[2] >= cfg.conf_floor and kb[2] >= cfg.conf_floor
    ]
    if not pairs:
        return 0.0
    return sum(hypot(ka[0] - kb[0], ka[1] - kb[1]) <= tol for ka, kb in pairs) / len(
        pairs
    )


def pose_nms(persons: List[Dict[str, Any]], cfg: CleanConfig) -> List[Dict[str, Any]]:
    """Drop near-identical duplicate instances, keeping the fuller/surer skeleton."""
    order = sorted(
        range(len(persons)),
        key=lambda i: (
            sum(kp[2] >= cfg.conf_floor for kp in persons[i]["keypoints"]),
            persons[i]["box_conf"],
        ),
        reverse=True,
    )
    keep: List[int] = []
    for idx in order:
        dup = any(
            box_iou(persons[idx]["bbox_xyxy"], persons[k]["bbox_xyxy"])
            >= cfg.nms_box_iou
            and _pose_similarity(persons[idx], persons[k], cfg) >= cfg.nms_sim_thresh
            for k in keep
        )
        if not dup:
            keep.append(idx)
    return [persons[i] for i in sorted(keep)]


def tighten_box(
    person: Dict[str, Any], cfg: CleanConfig, image_w: int, image_h: int
) -> Dict[str, Any]:
    """Refit the person box to its confident keypoints, with a small margin."""
    p = copy.deepcopy(person)
    pts = [(kp[0], kp[1]) for kp in p["keypoints"] if kp[2] >= cfg.conf_floor]
    if len(pts) < 2:
        return p
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    mx = cfg.tighten_margin * max(x2 - x1, cfg.min_box_px)
    my = cfg.tighten_margin * max(y2 - y1, cfg.min_box_px)
    p["bbox_xyxy"] = [
        max(0.0, x1 - mx),
        max(0.0, y1 - my),
        min(float(image_w), x2 + mx),
        min(float(image_h), y2 + my),
    ]
    return p


def clean_frame(
    persons: List[Dict[str, Any]], image_w: int, image_h: int, cfg: CleanConfig
) -> List[Dict[str, Any]]:
    """Run off-image/off-body demotion, cross-instance de-conflict, and pose NMS."""
    out = [
        demote_offbody_keypoints(
            demote_offimage_keypoints(p, image_w, image_h, cfg), cfg
        )
        for p in persons
    ]
    out = pose_nms(resolve_cross_instance_conflicts(out, cfg), cfg)
    return (
        [tighten_box(p, cfg, image_w, image_h) for p in out]
        if cfg.tighten_boxes
        else out
    )

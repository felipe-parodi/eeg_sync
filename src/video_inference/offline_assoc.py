"""Offline two-identity association for parent/child pose tracking.

The portal processes finished recordings with exactly two people of interest
(windows with extra people are excluded before inference). This module uses
that by solving identity offline instead of frame by frame:

1. Remove duplicate detections within a frame using keypoint similarity, so two
   people whose boxes overlap (a child on a parent's lap) are both kept.
2. Link confident detections into conservative tracklets (box overlap plus
   appearance), ending a tracklet whenever the match is ambiguous. Faint
   detections form their own tracklets, kept only if they persist. Tracklets
   are split where appearance and box size jump (an identity hop).
3. Label tracklets parent or child. Tracklets touched by a human anchor box take
   its label; a tracklet whose anchors disagree is split where its appearance
   changes most. Other tracklets are labeled by appearance similarity to the
   anchored ones plus spatial continuity, and a role never holds two tracklets
   at once. Without anchors, the two strongest co-occurring tracklets seed the
   roles and the taller person is the parent.
4. Fill short gaps in each role with faint detections that sit on the
   interpolated path.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# COCO-17 per-keypoint OKS sigmas.
COCO_SIGMAS = np.array(
    [
        0.026,
        0.025,
        0.025,
        0.035,
        0.035,
        0.079,
        0.079,
        0.072,
        0.072,
        0.062,
        0.062,
        0.107,
        0.107,
        0.087,
        0.087,
        0.089,
        0.089,
    ]
)
ROLES = ("parent", "child")
OUTPUT_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "role",
    "x1",
    "y1",
    "x2",
    "y2",
    "conf",
    "det_index",
    "filled",
]


@dataclass
class AssocConfig:
    """Tunable parameters for :func:`associate_two_people`.

    Attributes:
        conf_min: Detections below this confidence are ignored entirely.
        track_conf: Detections at or above this confidence build the main
            tracklets; fainter ones only form persistent tracklets or fill gaps.
        dedup_oks: Same-frame detections with keypoint similarity above this
            are treated as duplicates of one person.
        dedup_iou: Same-frame boxes with IoU above this are duplicates even if
            their keypoints disagree.
        link_iou: Minimum box IoU to continue a tracklet.
        link_app_weight: Weight of appearance distance in the linking cost.
        ambiguity_margin: A link is refused (the tracklet ends) when a rival
            detection or tracklet has a cost within this margin.
        max_gap_s: Longest gap a tracklet may bridge.
        min_faint_s: Minimum duration of a tracklet made of faint detections.
        overlap_tol: Frames a tracklet may overlap a role before it is
            considered a conflict (overlapping frames are not placed).
        max_overlap_frac: Larger overlaps are also tolerated up to this
            fraction of the tracklet's length.
        app_scale: Nats of parent-vs-child evidence per unit difference in
            appearance similarity to the two role prototypes.
        size_weight: Weight of the per-camera box-size evidence.
        evidence_weight: Scale of the summed parent-vs-child evidence in a
            tracklet's reward (per detection, clipped to +-3 nats).
        continuity_bonus: Reward for chaining two tracklets that continue
            spatially within ``continuity_gap_s``.
        jump_window_s: Chained tracklets closer in time than this must not
            jump further than ``jump_max`` body heights.
        jump_max: Maximum plausible displacement (in body heights) within
            ``jump_window_s``.
        jump_penalty: Cost of an implausible jump between chained tracklets.
        chain_rounds: Rounds of solving both role chains and refitting the
            appearance and size models.
        cooccur_discount: How much of a tracklet's role evidence is ignored
            for the frames it shares with the other role's chain (1 = all).
        rescue_conf: Tracklets left out of both chains with at least this
            mean confidence still fill a role that is free for most of their
            frames.
        change_window: Detections compared on each side of a candidate
            identity change inside a tracklet (18 = 3 s at 6 fps).
        change_threshold: Change score above which a tracklet is split at a
            suspected identity hop (about 7 is a sensible value). ``None``
            disables splitting; on the benchmark, anchor-local labels
            (``anchor_force_s``) handled hops better.
        anchor_force_s: If set, an anchor fixes its tracklet's role only
            within this many seconds of the anchor; the rest of the tracklet
            is labeled by evidence. ``None`` fixes the whole tracklet.
        continuity_gap_s: Max gap for the continuity bonus.
        anchor_iou: IoU needed to match an anchor box to a detection.
        static_min_s: Minimum duration for the static false-positive check.
        static_max_conf: Tracklets at or above this mean confidence are
            never treated as static false positives.
        static_max_motion: Center motion (std / box height) below which a
            long faint tracklet counts as static clutter.
        static_cluster_iou: Minimum median-box IoU to group fragmented
            motionless tracklets into one static background cluster.
        max_neg_evidence_frac: Cap on negative role evidence as a fraction of
            a tracklet's positive ``coverage_reward`` so long seated tracklets
            are not abandoned to the wrong role.
        fill_max_gap_s: Longest role gap filled from faint detections.
        fill_iou: IoU between a faint detection and the interpolated box
            needed to fill a gap frame.
        max_clutter_crops_per_tracklet: Max evenly spaced frames per tracklet
            scored by SigLIP 2 for clutter gating (``0`` scores all frames).
    """

    conf_min: float = 0.05
    track_conf: float = 0.3
    dedup_oks: float = 0.5
    dedup_iou: float = 0.8
    link_iou: float = 0.3
    link_app_weight: float = 0.5
    ambiguity_margin: float = 0.1
    max_gap_s: float = 0.75
    min_faint_s: float = 1.0
    overlap_tol: int = 2
    max_overlap_frac: float = 0.3
    app_scale: float = 10.0
    size_weight: float = 1.0
    evidence_weight: float = 0.5
    continuity_bonus: float = 3.0
    jump_window_s: float = 1.0
    jump_max: float = 1.0
    jump_penalty: float = 20.0
    chain_rounds: int = 2
    cooccur_discount: float = 0.8
    rescue_conf: float = 0.5
    change_window: int = 18
    change_threshold: float | None = None
    anchor_force_s: float | None = 10.0
    continuity_gap_s: float = 1.5
    anchor_iou: float = 0.5
    static_min_s: float = 10.0
    static_max_conf: float = 0.65
    static_max_motion: float = 0.03
    static_cluster_iou: float = 0.70
    max_neg_evidence_frac: float = 0.85
    fill_max_gap_s: float = 3.0
    fill_iou: float = 0.4
    siglip2_clutter_gate: bool = False
    clutter_bank_thr: float = 0.25
    max_clutter_crops_per_tracklet: int = 9


@dataclass
class FrameDetections:
    """All candidate detections in one frame."""

    frame_idx: int
    timestamp_s: float
    boxes: np.ndarray  # (n, 4) xyxy
    conf: np.ndarray  # (n,)
    keypoints: np.ndarray  # (n, 17, 3)
    embeddings: np.ndarray  # (n, d), L2-normalized
    clutter_scores: np.ndarray | None = None  # (n,) optional SigLIP 2 P(person_bank)
    window_name: str | None = None


def _is_in_exclusion(
    t: float, exclusion_windows: Sequence[tuple[float, float]]
) -> bool:
    """Return True if timestamp ``t`` lies strictly inside an exclusion window."""
    return any(ex_s < t < ex_e for ex_s, ex_e in exclusion_windows)


def _crosses_boundary(
    frames: Sequence[FrameDetections],
    p0: int,
    p1: int,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> bool:
    """Return True if ``p0 -> p1`` crosses a window boundary or exclusion gap."""
    w0 = frames[p0].window_name
    w1 = frames[p1].window_name
    if w0 is not None and w1 is not None and w0 != w1:
        return True
    t0 = frames[p0].timestamp_s
    t1 = frames[p1].timestamp_s
    if t1 < t0:
        return True
    for ex_s, ex_e in exclusion_windows:
        if t0 < ex_e and ex_s < t1:
            return True
    return False


@dataclass
class AnchorBoxes:
    """Human label for one frame: the parent's and the child's boxes."""

    timestamp_s: float
    parent_box: tuple[float, float, float, float]
    child_box: tuple[float, float, float, float]


@dataclass
class Tracklet:
    """A short run of detections believed to be one person."""

    frames: list[int] = field(default_factory=list)  # positions in the frame list
    dets: list[int] = field(default_factory=list)  # detection index in that frame
    boxes: list[np.ndarray] = field(default_factory=list)
    confs: list[float] = field(default_factory=list)
    embs: list[np.ndarray] = field(default_factory=list)
    clutter_scores: list[float] = field(default_factory=list)
    last_t: float = 0.0
    _run_emb_cache: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _run_emb_sum: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _run_emb_len: int = field(default=-1, init=False, repr=False, compare=False)
    _run_emb_n: int = field(default=5, init=False, repr=False, compare=False)

    def add(
        self,
        pos: int,
        det: int,
        box: np.ndarray,
        conf: float,
        emb: np.ndarray,
        t: float,
        clutter_score: float | None = None,
    ) -> None:
        """Append one detection."""
        prev_len = len(self.embs)
        self.frames.append(pos)
        self.dets.append(det)
        self.boxes.append(box)
        self.confs.append(conf)
        self.embs.append(emb)
        if clutter_score is not None:
            self.clutter_scores.append(float(clutter_score))
        self.last_t = t
        # Maintain O(D) rolling sum for the hot default n=5 window, recomputing
        # periodically to eliminate floating-point drift.
        n_win = self._run_emb_n
        if (
            self._run_emb_sum is not None
            and self._run_emb_len == prev_len
            and prev_len % 64 != 0
        ):
            self._run_emb_sum = self._run_emb_sum + np.asarray(emb, dtype=np.float64)
            if prev_len >= n_win:
                self._run_emb_sum = self._run_emb_sum - np.asarray(
                    self.embs[prev_len - n_win], dtype=np.float64
                )
            self._run_emb_len = prev_len + 1
            self._run_emb_cache = None
        else:
            self._run_emb_sum = None
            self._run_emb_cache = None
            self._run_emb_len = -1

    def median_clutter_score(self) -> float | None:
        """Median finite SigLIP 2 ``p_person_bank`` score across detections, or ``None``."""
        if not self.clutter_scores:
            return None
        vals = [v for v in self.clutter_scores if np.isfinite(v)]
        if not vals:
            return None
        return float(np.median(vals))

    @property
    def weight(self) -> float:
        """Total detection confidence (length x confidence)."""
        return float(sum(self.confs))

    def mean_conf(self) -> float:
        """Mean detection confidence."""
        return float(np.mean(self.confs))

    def mean_emb(self) -> np.ndarray:
        """Confidence-weighted, L2-normalized mean embedding."""
        e = np.average(
            np.asarray(self.embs), axis=0, weights=np.asarray(self.confs) + 1e-6
        )
        return e / (np.linalg.norm(e) + 1e-12)

    def running_emb(self, n: int = 5) -> np.ndarray:
        """Cached mean embedding of the last ``n`` detections."""
        cur_len = len(self.embs)
        if (
            self._run_emb_cache is not None
            and self._run_emb_len == cur_len
            and self._run_emb_n == n
        ):
            return self._run_emb_cache
        if (
            self._run_emb_sum is not None
            and self._run_emb_len == cur_len
            and self._run_emb_n == n
        ):
            e_sum = self._run_emb_sum
        else:
            tail = np.asarray(self.embs[-n:], dtype=np.float64)
            e_sum = np.sum(tail, axis=0)
            self._run_emb_sum = e_sum
            self._run_emb_len = cur_len
            self._run_emb_n = n
        e = e_sum / max(min(cur_len, n), 1)
        out = e / (float(np.linalg.norm(e)) + 1e-12)
        self._run_emb_cache = out
        return out

    def median_height(self) -> float:
        """Median box height in pixels."""
        return float(np.median([b[3] - b[1] for b in self.boxes]))

    def split(self, at_pos: int) -> tuple[Tracklet, Tracklet]:
        """Split into frames before ``at_pos`` and frames from ``at_pos`` on."""
        a, b = Tracklet(), Tracklet()
        has_clutter = len(self.clutter_scores) == len(self.frames)
        for i, pos in enumerate(self.frames):
            target = a if pos < at_pos else b
            target.frames.append(pos)
            target.dets.append(self.dets[i])
            target.boxes.append(self.boxes[i])
            target.confs.append(self.confs[i])
            target.embs.append(self.embs[i])
            if has_clutter:
                target.clutter_scores.append(self.clutter_scores[i])
        return a, b


def _box_iou_pair(a: np.ndarray, b: np.ndarray) -> float:
    """Scalar IoU between two xyxy boxes (avoids 3D broadcasting overhead)."""
    ix1 = float(a[0]) if float(a[0]) >= float(b[0]) else float(b[0])
    iy1 = float(a[1]) if float(a[1]) >= float(b[1]) else float(b[1])
    ix2 = float(a[2]) if float(a[2]) <= float(b[2]) else float(b[2])
    iy2 = float(a[3]) if float(a[3]) <= float(b[3]) else float(b[3])
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = max(float(a[2] - a[0]), 0.0) * max(float(a[3] - a[1]), 0.0)
    area_b = max(float(b[2] - b[0]), 0.0) * max(float(b[3] - b[1]), 0.0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def keypoint_similarity(
    a: np.ndarray, b: np.ndarray, scale: float, vis_thresh: float = 0.3
) -> float:
    """OKS-style similarity of two COCO-17 skeletons.

    Args:
        a: (17, 3) keypoints (x, y, conf).
        b: (17, 3) keypoints (x, y, conf).
        scale: Person scale in pixels (square root of box area).
        vis_thresh: Keypoints below this confidence in either skeleton are ignored.

    Returns:
        Similarity in [0, 1], or ``nan`` when fewer than 3 keypoints are shared.
    """
    vis = (a[:, 2] > vis_thresh) & (b[:, 2] > vis_thresh)
    if vis.sum() < 3 or scale <= 0:
        return float("nan")
    d2 = np.sum((a[vis, :2] - b[vis, :2]) ** 2, axis=1)
    k2 = (2 * COCO_SIGMAS[vis]) ** 2
    return float(np.mean(np.exp(-d2 / (2 * scale**2 * k2))))


_TORSO_KPS: tuple[int, ...] = (5, 6, 11, 12)
_CLOSEUP_DEDUP_IOU: float = 0.75
_TORSO_DEDUP_IOU: float = 0.65
_TORSO_DEDUP_CENTER_FRAC: float = 0.15
_REID_DEDUP_IOU: float = 0.50
_REID_DEDUP_COS: float = 0.85
_DISTINCT_NOSE_CONF: float = 0.40
_DISTINCT_NOSE_DIST_PX: float = 20.0


def _has_distinct_heads(kps_a: np.ndarray, kps_b: np.ndarray) -> bool:
    """Return True if both skeletons have confident noses >= 20 px apart."""
    if kps_a.ndim != 2 or kps_b.ndim != 2 or kps_a.shape[0] < 1 or kps_b.shape[0] < 1:
        return False
    na = kps_a[0]
    nb = kps_b[0]
    if float(na[2]) < _DISTINCT_NOSE_CONF or float(nb[2]) < _DISTINCT_NOSE_CONF:
        return False
    if not (np.isfinite(na[:2]).all() and np.isfinite(nb[:2]).all()):
        return False
    dx = float(na[0] - nb[0])
    dy = float(na[1] - nb[1])
    return (dx * dx + dy * dy) >= (_DISTINCT_NOSE_DIST_PX * _DISTINCT_NOSE_DIST_PX)


def _torso_center(kps: np.ndarray, vis_thresh: float = 0.3) -> np.ndarray | None:
    """Mean ``(x, y)`` of visible COCO torso keypoints (5, 6, 11, 12), or ``None``."""
    if kps.ndim != 2 or kps.shape[0] <= max(_TORSO_KPS):
        return None
    pts = [
        kps[k, :2]
        for k in _TORSO_KPS
        if np.isfinite(kps[k, :2]).all() and float(kps[k, 2]) > vis_thresh
    ]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def dedup_frame(frame: FrameDetections, cfg: AssocConfig) -> np.ndarray:
    """Return indices of non-duplicate detections in one frame, by confidence.

    Unlike box NMS, two strongly overlapping boxes are both kept when their
    skeletons differ (child on lap, hug) or when both detections have confident
    distinct noses (``>= 20 px`` apart). Shifted close-up duplicates on the
    same adult (``IoU >= 0.50`` and ReID ``cos_sim >= 0.85``, or high close-up
    box/torso/OKS overlap without distinct heads) are collapsed to the higher-
    confidence box.
    """
    order = np.argsort(-frame.conf)
    order = order[frame.conf[order] >= cfg.conf_min]
    if len(order) <= 1:
        return np.asarray(order, dtype=int)
    iou = box_iou_matrix(frame.boxes, frame.boxes)
    has_embs = (
        frame.embeddings is not None
        and frame.embeddings.ndim == 2
        and len(frame.embeddings) == len(frame.boxes)
        and frame.embeddings.shape[1] > 0
    )
    if has_embs:
        emb_norms = np.linalg.norm(frame.embeddings, axis=1)
        valid_emb = emb_norms > 1e-6
    else:
        emb_norms = np.zeros(len(frame.boxes), dtype=float)
        valid_emb = np.zeros(len(frame.boxes), dtype=bool)
    keep: list[int] = []
    for j in order:
        j_int = int(j)
        duplicate = False
        bj = frame.boxes[j_int]
        hj = max(float(bj[3] - bj[1]), 1.0)
        for i in keep:
            if iou[i, j_int] > cfg.dedup_iou:
                duplicate = True
                break
            distinct_heads = _has_distinct_heads(
                frame.keypoints[i], frame.keypoints[j_int]
            )
            if distinct_heads:
                continue
            if iou[i, j_int] >= _CLOSEUP_DEDUP_IOU:
                duplicate = True
                break
            if iou[i, j_int] >= _REID_DEDUP_IOU and valid_emb[i] and valid_emb[j_int]:
                cos_sim = float(
                    (frame.embeddings[i] @ frame.embeddings[j_int])
                    / (emb_norms[i] * emb_norms[j_int])
                )
                if cos_sim >= _REID_DEDUP_COS:
                    duplicate = True
                    break
            bi = frame.boxes[i]
            hi = max(float(bi[3] - bi[1]), 1.0)
            if iou[i, j_int] >= _TORSO_DEDUP_IOU:
                tc_i = _torso_center(frame.keypoints[i])
                tc_j = _torso_center(frame.keypoints[j_int])
                if tc_i is not None and tc_j is not None:
                    if float(
                        np.linalg.norm(tc_i - tc_j)
                    ) < _TORSO_DEDUP_CENTER_FRAC * min(hi, hj):
                        duplicate = True
                        break
            scale = float(np.sqrt(max((bi[2] - bi[0]) * (bi[3] - bi[1]), 1.0)))
            oks = keypoint_similarity(frame.keypoints[i], frame.keypoints[j_int], scale)
            if not np.isnan(oks) and oks > cfg.dedup_oks:
                duplicate = True
                break
        if not duplicate:
            keep.append(j_int)
    return np.asarray(keep, dtype=int)


def build_tracklets(
    frames: Sequence[FrameDetections],
    cfg: AssocConfig,
    candidates: Sequence[np.ndarray] | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> list[Tracklet]:
    """Link per-frame detections into conservative tracklets.

    Matching between active tracklets and the current frame's detections uses
    the Hungarian algorithm on ``(1 - IoU) + w * (1 - appearance similarity)``,
    gated by ``link_iou``. A link is refused when a rival detection or rival
    tracklet is nearly as good (``ambiguity_margin``): the tracklet then ends
    and the detection starts a new one, so tracklets do not hop between people.
    A tracklet also ends after ``max_gap_s`` without a match or at any
    analysis-window / exclusion boundary.

    Args:
        frames: Per-frame detections.
        cfg: Association parameters.
        candidates: Optional per-frame detection indices to use; defaults to
            :func:`dedup_frame` of each frame.
        exclusion_windows: Optional ``(start_s, end_s)`` exclusion spans that
            tracklets must never bridge across.

    Returns:
        All tracklets.
    """
    finished: list[Tracklet] = []
    active: list[Tracklet] = []
    margin = cfg.ambiguity_margin
    for pos, frame in enumerate(frames):
        t = frame.timestamp_s
        still = []
        for tr in active:
            can_continue = (
                0.0 <= t - tr.last_t <= cfg.max_gap_s + 1e-6
                and not _crosses_boundary(frames, tr.frames[-1], pos, exclusion_windows)
            )
            (still if can_continue else finished).append(tr)
        active = still
        cand = (
            dedup_frame(frame, cfg)
            if candidates is None
            else np.asarray(candidates[pos])
        )
        matched_dets: set[int] = set()
        ended: set[int] = set()
        if active and len(cand):
            last_boxes = np.asarray([tr.boxes[-1] for tr in active])
            iou = box_iou_matrix(last_boxes, frame.boxes[cand])
            run = np.asarray([tr.running_emb() for tr in active])
            app = run @ frame.embeddings[cand].T
            cost = (1 - iou) + cfg.link_app_weight * (1 - app)
            valid = iou >= cfg.link_iou
            cost = np.where(valid, cost, 1e6)
            rows, cols = linear_sum_assignment(cost)
            n_rows, n_cols = cost.shape
            for r, c in zip(rows, cols):
                if not valid[r, c]:
                    continue
                cur = float(cost[r, c])
                thresh = cur + margin
                cost[r, c] = np.inf
                rival_det = n_cols > 1 and float(cost[r].min()) < thresh
                rival_trk = (
                    (not rival_det) and n_rows > 1 and float(cost[:, c].min()) < thresh
                )
                cost[r, c] = cur
                if rival_det or rival_trk:
                    ended.add(r)
                    continue
                d = int(cand[c])
                c_score = (
                    float(frame.clutter_scores[d])
                    if frame.clutter_scores is not None
                    else None
                )
                active[r].add(
                    pos,
                    d,
                    frame.boxes[d],
                    float(frame.conf[d]),
                    frame.embeddings[d],
                    t,
                    clutter_score=c_score,
                )
                matched_dets.add(d)
        if ended:
            finished.extend(tr for i, tr in enumerate(active) if i in ended)
            active = [tr for i, tr in enumerate(active) if i not in ended]
        for d in cand:
            if int(d) in matched_dets:
                continue
            tr = Tracklet()
            c_score = (
                float(frame.clutter_scores[int(d)])
                if frame.clutter_scores is not None
                else None
            )
            tr.add(
                pos,
                int(d),
                frame.boxes[d],
                float(frame.conf[d]),
                frame.embeddings[d],
                t,
                clutter_score=c_score,
            )
            active.append(tr)
    return finished + active


def _find_det(
    frame: FrameDetections, box: Sequence[float], min_iou: float
) -> int | None:
    if len(frame.boxes) == 0:
        return None
    iou = box_iou_matrix(np.asarray([box], dtype=float), frame.boxes)[0]
    best = int(np.argmax(iou))
    return best if iou[best] >= min_iou else None


def _change_scores(tr: Tracklet, window: int) -> np.ndarray:
    """Identity-change score before each detection of a tracklet.

    Compares the ``window`` detections before and after each index: a drop in
    mean appearance similarity and a jump in median log box height both raise
    the score. Indices too close to either end score 0.
    """
    n = len(tr.frames)
    scores = np.zeros(n)
    if n < 2 * window + 1:
        return scores
    log_h = np.log(np.maximum([b[3] - b[1] for b in tr.boxes], 1.0))
    embs = np.asarray(tr.embs)
    csum = np.vstack([np.zeros(embs.shape[1]), np.cumsum(embs, axis=0)])
    for i in range(window, n - window + 1):
        before = csum[i] - csum[i - window]
        after = csum[i + window] - csum[i]
        cos = float(
            before @ after / (np.linalg.norm(before) * np.linalg.norm(after) + 1e-12)
        )
        dh = abs(
            float(np.median(log_h[i - window : i]) - np.median(log_h[i : i + window]))
        )
        scores[i] = (0.95 - cos) / 0.05 + dh / 0.15
    return scores


def _split_at_identity_changes(
    tracklets: list[Tracklet], cfg: AssocConfig
) -> list[Tracklet]:
    """Split tracklets where appearance and size change abruptly (identity hops).

    Two people crossing can make a tracker swap them; each half of a swapped
    tracklet is then labeled on its own evidence.
    """
    if cfg.change_threshold is None:
        return [t for t in tracklets if t.frames]
    out: list[Tracklet] = []
    for tr in tracklets:
        scores = _change_scores(tr, cfg.change_window)
        cuts: list[int] = []
        order = np.argsort(-scores)
        for i in order:
            if scores[i] < cfg.change_threshold:
                break
            if all(abs(int(i) - c) >= cfg.change_window for c in cuts):
                cuts.append(int(i))
        if not cuts:
            out.append(tr)
            continue
        rest = tr
        for i in sorted(cuts, reverse=True):
            rest, tail = rest.split(tr.frames[i])
            out.append(tail)
        out.append(rest)
    return [t for t in out if t.frames]


_CONTINUITY_MIN_STEP_IOU: float = 0.30
_CONTINUITY_MAX_HEIGHT_RATIO: float = 1.60
_CONTINUITY_MIN_APP_COS: float = 0.50
_CONTINUITY_CHANGE_THR: float = 7.0


def _tracklet_internal_breaks(
    tr: Tracklet,
    times: np.ndarray,
    *,
    max_step_gap_s: float = 0.75,
    frames: Sequence[FrameDetections] | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
    change_window: int = 18,
) -> tuple[bool, list[int]]:
    """Inspect a tracklet for temporal gaps or internal appearance/motion breaks.

    Returns:
        ``(has_time_gap, hard_breaks)`` where ``has_time_gap`` is True if any
        adjacent step exceeds ``max_step_gap_s`` (coarse temporal sampling or
        missing-frame jump) and ``hard_breaks`` lists sorted local indices ``i``
        (``1 <= i < len(tr.frames)``) where an appearance, box/motion, window,
        or exclusion discontinuity occurs.
    """
    n = len(tr.frames)
    if n <= 1:
        return False, []
    has_time_gap = False
    hard_breaks_set: set[int] = set()
    for idx in range(1, n):
        p0 = tr.frames[idx - 1]
        p1 = tr.frames[idx]
        t0 = float(times[p0])
        t1 = float(times[p1])
        dt = t1 - t0
        if dt < 0.0 or dt > max_step_gap_s + 1e-6:
            has_time_gap = True
        crossed = False
        if frames is not None:
            crossed = _crosses_boundary(frames, p0, p1, exclusion_windows)
        elif exclusion_windows:
            crossed = t1 < t0 or any(
                t0 < ex_e and ex_s < t1 for ex_s, ex_e in exclusion_windows
            )
        if crossed:
            hard_breaks_set.add(idx)
            continue
        b0 = tr.boxes[idx - 1]
        b1 = tr.boxes[idx]
        if _box_iou_pair(b0, b1) < _CONTINUITY_MIN_STEP_IOU:
            hard_breaks_set.add(idx)
            continue
        h0 = max(float(b0[3] - b0[1]), 1.0)
        h1 = max(float(b1[3] - b1[1]), 1.0)
        if max(h0, h1) / min(h0, h1) > _CONTINUITY_MAX_HEIGHT_RATIO:
            hard_breaks_set.add(idx)
            continue

    if len(tr.embs) == n:
        embs = np.asarray(tr.embs, dtype=np.float64)
        for idx in range(1, n):
            if idx in hard_breaks_set:
                continue
            before = embs[max(0, idx - 3) : idx].mean(axis=0)
            after = embs[idx : min(n, idx + 3)].mean(axis=0)
            nb = float(np.linalg.norm(before))
            na = float(np.linalg.norm(after))
            if nb > 1e-6 and na > 1e-6:
                if float(before @ after / (nb * na)) < _CONTINUITY_MIN_APP_COS:
                    hard_breaks_set.add(idx)
        win = min(change_window, max(3, n // 4))
        if n >= 2 * win + 1:
            scores = _change_scores(tr, win)
            if float(np.max(scores)) >= _CONTINUITY_CHANGE_THR:
                order = np.argsort(-scores)
                peaks: list[int] = []
                for idx_raw in order:
                    idx_i = int(idx_raw)
                    if scores[idx_i] < _CONTINUITY_CHANGE_THR:
                        break
                    if all(abs(idx_i - p) >= win for p in peaks):
                        peaks.append(idx_i)
                        hard_breaks_set.add(idx_i)
    return has_time_gap, sorted(hard_breaks_set)


def _localize_anchor_labels(
    tracklets: list[Tracklet],
    votes: dict[int, list[tuple[int, str]]],
    times: np.ndarray,
    window_s: float,
    frames: Sequence[FrameDetections] | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
    *,
    max_step_gap_s: float = 0.75,
    change_window: int = 18,
) -> tuple[list[Tracklet], dict[int, str]]:
    """Propagate anchor labels across unbroken tracklets; localize across breaks.

    When an anchor falls on a continuous, high-continuity tracklet (no internal
    appearance, motion, temporal-gap, analysis-window, or exclusion break), the
    anchor's role propagates across the intact tracklet instead of chopping one
    continuous person at ``t_anchor +- window_s``. Separate unlinked tracklets
    remain unforced and are labeled by evidence. Tracklets that do contain an
    internal break or coarse temporal gap fall back to ``+- window_s`` interval
    localization bounded by any internal breaks.
    """
    out: list[Tracklet] = []
    labels: dict[int, str] = {}
    for k, tr in enumerate(tracklets):
        if k not in votes or not votes[k]:
            out.append(tr)
            continue
        role = votes[k][0][1]
        positions = [p for p, _ in votes[k]]
        n_det = len(tr.frames)
        has_time_gap, hard_breaks = _tracklet_internal_breaks(
            tr,
            times,
            max_step_gap_s=max_step_gap_s,
            frames=frames,
            exclusion_windows=exclusion_windows,
            change_window=change_window,
        )
        if not has_time_gap and not hard_breaks:
            # High-continuity unbroken tracklet: keep intact without chopping
            # at t_anchor +- window_s, while still respecting window/exclusion
            # membership of the anchor frames.
            anchor_windows = {
                frames[p].window_name
                for p in positions
                if frames is not None and frames[p].window_name is not None
            }
            all_same_window = (
                frames is None
                or not anchor_windows
                or all(
                    frames[q].window_name is None
                    or frames[q].window_name in anchor_windows
                    for q in tr.frames
                )
            )
            if all_same_window:
                labels[len(out)] = role
                out.append(tr)
                continue

        # Tracklet has a coarse time gap or internal break: keep local
        # +- window_s intervals bounded by any hard appearance/motion breaks.
        pos_to_idx = {q: i for i, q in enumerate(tr.frames)}
        forced_mask = np.zeros(n_det, dtype=bool)
        for p in positions:
            t_anchor = float(times[p])
            t_lo = t_anchor - window_s
            t_hi = t_anchor + window_s
            for ex_s, ex_e in exclusion_windows:
                if ex_e <= t_anchor:
                    t_lo = max(t_lo, ex_e)
                elif ex_s >= t_anchor:
                    t_hi = min(t_hi, ex_s)
            anchor_w = frames[p].window_name if frames is not None else None
            seg_lo = 0
            seg_hi = n_det
            if hard_breaks and p in pos_to_idx:
                p_idx = pos_to_idx[p]
                for br in hard_breaks:
                    if br <= p_idx:
                        seg_lo = max(seg_lo, br)
                    else:
                        seg_hi = min(seg_hi, br)
                        break
            for idx in range(seg_lo, seg_hi):
                q = tr.frames[idx]
                if not (t_lo <= float(times[q]) <= t_hi):
                    continue
                if (
                    frames is not None
                    and anchor_w is not None
                    and frames[q].window_name is not None
                    and frames[q].window_name != anchor_w
                ):
                    continue
                forced_mask[idx] = True

        # Split into maximal contiguous runs of forced vs unforced detections.
        start = 0
        while start < n_det:
            is_forced = bool(forced_mask[start])
            end = start + 1
            while end < n_det and bool(forced_mask[end]) == is_forced:
                end += 1
            piece = Tracklet(
                frames=tr.frames[start:end],
                dets=tr.dets[start:end],
                boxes=tr.boxes[start:end],
                confs=tr.confs[start:end],
                embs=tr.embs[start:end],
                last_t=float(times[tr.frames[end - 1]]),
                clutter_scores=(
                    tr.clutter_scores[start:end]
                    if len(tr.clutter_scores) == len(tr.frames)
                    else []
                ),
            )
            if is_forced:
                labels[len(out)] = role
            out.append(piece)
            start = end
    return out, labels


def _anchor_votes(
    frames: Sequence[FrameDetections],
    tracklets: list[Tracklet],
    anchors: Sequence[AnchorBoxes],
    cfg: AssocConfig,
) -> dict[int, list[tuple[int, str]]]:
    """Map tracklet index -> list of (frame position, role) anchor votes.

    Matching within each anchor frame is strictly 1-to-1 between the parent
    and child anchor boxes and the frame's detections so a single detection
    can never receive conflicting votes from the same anchor.
    """
    times = np.asarray([f.timestamp_s for f in frames])
    owner = {
        (pos, det): k
        for k, tr in enumerate(tracklets)
        for pos, det in zip(tr.frames, tr.dets)
    }
    votes: dict[int, list[tuple[int, str]]] = {}
    for anchor in anchors:
        if not len(times):
            break
        pos = int(np.argmin(np.abs(times - anchor.timestamp_s)))
        if abs(times[pos] - anchor.timestamp_s) > 0.05:
            continue
        frame_boxes = frames[pos].boxes
        if len(frame_boxes) == 0:
            continue
        anchor_boxes = np.asarray([anchor.parent_box, anchor.child_box], dtype=float)
        iou = box_iou_matrix(anchor_boxes, frame_boxes)
        cost = np.where(iou >= cfg.anchor_iou, -iou, 1e6)
        rows, cols = linear_sum_assignment(cost)
        for r_idx, det in zip(rows, cols):
            det_i = int(det)
            if iou[r_idx, det_i] < cfg.anchor_iou:
                continue
            if (pos, det_i) not in owner:
                continue
            votes.setdefault(owner[(pos, det_i)], []).append((pos, ROLES[int(r_idx)]))
    return votes


def _best_split(tr: Tracklet, lo_pos: int, hi_pos: int) -> int:
    """Frame position in (lo_pos, hi_pos] where appearance changes the most."""
    idx = [i for i, p in enumerate(tr.frames) if lo_pos < p <= hi_pos]
    if not idx:
        return max(lo_pos + 1, min(hi_pos, (lo_pos + hi_pos + 1) // 2))
    embs = np.asarray(tr.embs)
    best_i, best_sim = idx[0], np.inf
    for i in idx:
        before_slice = embs[max(0, i - 3) : i]
        after_slice = embs[i : i + 3]
        if len(before_slice) == 0 or len(after_slice) == 0:
            continue
        before = before_slice.mean(axis=0)
        after = after_slice.mean(axis=0)
        sim = float(
            before @ after / (np.linalg.norm(before) * np.linalg.norm(after) + 1e-12)
        )
        if sim < best_sim:
            best_i, best_sim = i, sim
    return tr.frames[best_i]


def _dedup_same_frame_votes(
    raw_votes: Sequence[tuple[int, str]],
) -> list[tuple[int, str]]:
    """Collapse duplicate votes at the same frame; drop same-frame conflicts."""
    by_pos: dict[int, set[str]] = {}
    for pos, role in raw_votes:
        by_pos.setdefault(pos, set()).add(role)
    return [
        (pos, next(iter(roles)))
        for pos, roles in sorted(by_pos.items())
        if len(roles) == 1
    ]


def _split_conflicting(
    tracklets: list[Tracklet], votes: dict[int, list[tuple[int, str]]]
) -> tuple[list[Tracklet], dict[int, str]]:
    """Split tracklets whose anchors disagree; return per-tracklet anchor labels."""
    out: list[Tracklet] = []
    labels: dict[int, str] = {}
    for k, tr in enumerate(tracklets):
        pieces = [(tr, _dedup_same_frame_votes(votes.get(k, [])))]
        done: list[tuple[Tracklet, list[tuple[int, str]]]] = []
        while pieces:
            piece, pv = pieces.pop()
            change = next(
                (i for i in range(1, len(pv)) if pv[i][1] != pv[i - 1][1]), None
            )
            if change is None:
                done.append((piece, pv))
                continue
            lo_pos = pv[change - 1][0]
            hi_pos = pv[change][0]
            at = _best_split(piece, lo_pos, hi_pos)
            at = max(lo_pos + 1, min(hi_pos, at))
            left, right = piece.split(at)
            left_pv = [v for v in pv if v[0] < at]
            right_pv = [v for v in pv if v[0] >= at]
            if len(left_pv) == len(pv) or len(right_pv) == len(pv):
                done.append((piece, []))
                continue
            pieces.append((left, left_pv))
            pieces.append((right, right_pv))
        for piece, pv in done:
            if not piece.frames:
                continue
            if pv:
                labels[len(out)] = pv[0][1]
            out.append(piece)
    return out, labels


def _seed_without_anchors(
    tracklets: list[Tracklet], static: np.ndarray | None = None
) -> dict[int, str]:
    """Pick the two strongest co-occurring non-static tracklets; taller = parent."""
    order = sorted(
        (k for k in range(len(tracklets)) if static is None or not bool(static[k])),
        key=lambda k: -tracklets[k].weight,
    )
    if not order:
        return {}
    a = order[0]
    frames_a = set(tracklets[a].frames)
    b = next((k for k in order[1:] if frames_a & set(tracklets[k].frames)), None)
    if b is None:
        return {a: "parent"}
    if tracklets[a].median_height() >= tracklets[b].median_height():
        return {a: "parent", b: "child"}
    return {a: "child", b: "parent"}


_FAINT_STATIC_CONF: float = 0.35
_DEAD_STATIC_MAX_MOTION: float = 0.008
_DEAD_STATIC_MAX_STEP: float = 0.0025


def _tracklet_box_motion(tr: Tracklet) -> tuple[float, float, np.ndarray]:
    """Return ``(center_std_over_h, median_step_over_h, median_box)``."""
    boxes = np.asarray(tr.boxes, dtype=np.float64)
    med_box = np.median(boxes, axis=0)
    height = max(float(med_box[3] - med_box[1]), 1.0)
    if len(boxes) < 2:
        return 0.0, 0.0, med_box
    centers = 0.5 * (boxes[:, :2] + boxes[:, 2:])
    motion = float(np.max(np.std(centers, axis=0))) / height
    diffs = np.diff(centers, axis=0)
    med_step = float(np.median(np.hypot(diffs[:, 0], diffs[:, 1]))) / height
    return motion, med_step, med_box


def _is_motionless_clutter_kinematics(
    mean_conf: float,
    motion: float,
    med_step: float,
    cfg: AssocConfig,
) -> bool:
    """Two-tier motionless clutter check separating static objects from seated humans.

    - Faint detections (``conf < 0.35``): rejected when overall center jitter
      is below ``cfg.static_max_motion`` (0.03) OR frame-to-frame median step
      is sub-pixel frozen (``< 0.0025 * h``, catching edge-flickering pillars).
    - Medium-confidence detections (``0.35 <= conf < cfg.static_max_conf``):
      require dead-frozen kinematics (``motion < 0.008`` and
      ``med_step < 0.0025``) so real seated adults/children (typically
      ``motion ~ 0.011–0.027``, ``med_step >= 0.0026``) are never falsely
      discarded while static foam wall pillars (``motion ~ 0.0007–0.0015``)
      are cleanly rejected.
    """
    if mean_conf >= cfg.static_max_conf:
        return False
    if mean_conf < _FAINT_STATIC_CONF:
        return motion < cfg.static_max_motion or med_step < _DEAD_STATIC_MAX_STEP
    return motion < min(cfg.static_max_motion, _DEAD_STATIC_MAX_MOTION) and (
        med_step < _DEAD_STATIC_MAX_STEP
    )


def _is_static_false_positive(
    tr: Tracklet, times: np.ndarray, cfg: AssocConfig
) -> bool:
    """Long, low/medium-conf, motionless tracklets are scene clutter (coat, foam pillar).

    A seated person still moves a little (breathing, hands, leaning) and has
    higher confidence, whereas static background objects stay dead-frozen.
    """
    duration = float(times[tr.frames[-1]] - times[tr.frames[0]])
    mean_conf = tr.mean_conf()
    if duration < cfg.static_min_s or mean_conf >= cfg.static_max_conf:
        return False
    motion, med_step, _ = _tracklet_box_motion(tr)
    return _is_motionless_clutter_kinematics(mean_conf, motion, med_step, cfg)


_BORDERLINE_STATIC_CLUTTER_THR: float = 0.55
_STATIONARY_MIN_S: float = 5.0
_STATIONARY_MAX_MOTION_DIAG: float = 0.03


def _is_stationary_tracklet(
    tr: Tracklet,
    times: np.ndarray,
    *,
    min_s: float = _STATIONARY_MIN_S,
    max_motion_diag: float = _STATIONARY_MAX_MOTION_DIAG,
) -> bool:
    """Return True if a tracklet spans >= ``min_s`` with center std < ``max_motion_diag * diag``."""
    if len(tr.frames) < 2:
        return False
    duration = float(times[tr.frames[-1]] - times[tr.frames[0]])
    if duration < min_s:
        return False
    boxes = np.asarray(tr.boxes, dtype=np.float64)
    centers = 0.5 * (boxes[:, :2] + boxes[:, 2:])
    widths = np.maximum(boxes[:, 2] - boxes[:, 0], 1.0)
    heights = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    diag = float(np.median(np.hypot(widths, heights)))
    motion = float(np.max(np.std(centers, axis=0))) / max(diag, 1.0)
    return motion < max_motion_diag


def _is_clutter_tracklet(tr: Tracklet, times: np.ndarray, cfg: AssocConfig) -> bool:
    """Decide whether a tracklet is background clutter.

    When ``cfg.siglip2_clutter_gate`` is enabled and the tracklet carries
    SigLIP 2 ``p_person_bank`` scores, rejects crops below ``cfg.clutter_bank_thr``
    as well as completely stationary borderline tracklets (``median < 0.55``
    with near-zero motion over ``>= 5 s``), while keeping seated humans above
    ``0.55`` and moving humans above ``cfg.clutter_bank_thr``. Otherwise falls
    back to :func:`_is_static_false_positive`.
    """
    if cfg.siglip2_clutter_gate:
        med = tr.median_clutter_score()
        if med is not None:
            if med < cfg.clutter_bank_thr:
                return True
            if med < _BORDERLINE_STATIC_CLUTTER_THR and (
                _is_static_false_positive(tr, times, cfg)
                or _is_stationary_tracklet(tr, times)
            ):
                return True
            return False
    return _is_static_false_positive(tr, times, cfg)


def _detect_static_clutter_mask(
    tracklets: list[Tracklet], times: np.ndarray, cfg: AssocConfig
) -> np.ndarray:
    """Identify static background clutter tracklets, including fragmented spans.

    Combines per-tracklet :func:`_is_clutter_tracklet` with a spatial-cluster
    check across fragmented motionless tracklets occupying the same pixel box
    (``IoU >= cfg.static_cluster_iou``) so static wall columns or furniture
    stay rejected even when intermittent detection breaks them into ``< 10 s``
    tracklets. When ``cfg.siglip2_clutter_gate`` is enabled, tracklets with
    confident human SigLIP 2 scores (``median >= 0.55``) are protected from
    motion-only cluster rejection.
    """
    n = len(tracklets)
    static = np.asarray(
        [_is_clutter_tracklet(tr, times, cfg) for tr in tracklets],
        dtype=bool,
    )
    if n < 2:
        return static

    cand_indices: list[int] = []
    cand_med_boxes: list[np.ndarray] = []
    cand_steps: list[float] = []
    for k, tr in enumerate(tracklets):
        if len(tr.frames) < 2:
            continue
        mean_conf = tr.mean_conf()
        if not static[k]:
            if cfg.siglip2_clutter_gate:
                med_c = tr.median_clutter_score()
                if med_c is not None and med_c >= _BORDERLINE_STATIC_CLUTTER_THR:
                    continue
            if mean_conf >= cfg.static_max_conf:
                continue
        motion, med_step, med_box = _tracklet_box_motion(tr)
        if not static[k] and not _is_motionless_clutter_kinematics(
            mean_conf, motion, med_step, cfg
        ):
            continue
        cand_indices.append(k)
        cand_med_boxes.append(med_box)
        cand_steps.append(med_step)

    m = len(cand_indices)
    if m >= 2:
        iou_mat = box_iou_matrix(
            np.asarray(cand_med_boxes, dtype=np.float64),
            np.asarray(cand_med_boxes, dtype=np.float64),
        )
        visited = [False] * m
        min_active_s = 0.25 * cfg.static_min_s
        for i in range(m):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            comp: list[int] = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in range(m):
                    if not visited[v] and iou_mat[u, v] >= cfg.static_cluster_iou:
                        visited[v] = True
                        stack.append(v)
            if len(comp) < 2:
                continue
            trk_ids = [cand_indices[u] for u in comp]
            has_seed_static = any(bool(static[k]) for k in trk_ids)
            all_boxes = np.vstack(
                [np.asarray(tracklets[k].boxes, dtype=np.float64) for k in trk_ids]
            )
            all_centers = 0.5 * (all_boxes[:, :2] + all_boxes[:, 2:])
            cluster_h = max(float(np.median(all_boxes[:, 3] - all_boxes[:, 1])), 1.0)
            cluster_motion = float(np.max(np.std(all_centers, axis=0))) / cluster_h
            cluster_step = float(np.median([cand_steps[u] for u in comp]))
            cluster_conf = float(
                np.mean([c for k in trk_ids for c in tracklets[k].confs])
            )
            if has_seed_static:
                for k in trk_ids:
                    static[k] = True
                continue
            if not _is_motionless_clutter_kinematics(
                cluster_conf, cluster_motion, cluster_step, cfg
            ):
                continue
            t_min = min(float(times[tracklets[k].frames[0]]) for k in trk_ids)
            t_max = max(float(times[tracklets[k].frames[-1]]) for k in trk_ids)
            span = t_max - t_min
            sum_dur = sum(
                float(times[tracklets[k].frames[-1]] - times[tracklets[k].frames[0]])
                for k in trk_ids
            )
            total_frames = sum(len(tracklets[k].frames) for k in trk_ids)
            if (
                span >= cfg.static_min_s
                and sum_dur >= min_active_s
                and total_frames >= 6
            ):
                for k in trk_ids:
                    static[k] = True

    # Also suppress isolated 1-frame low-conf blips sitting directly on a
    # confirmed static clutter box (e.g. single-frame foam pillar flickers).
    if static.any():
        static_boxes = np.asarray(
            [
                np.median(np.asarray(tracklets[k].boxes, dtype=np.float64), axis=0)
                for k in np.flatnonzero(static)
            ],
            dtype=np.float64,
        )
        for k, tr in enumerate(tracklets):
            if static[k] or len(tr.frames) != 1:
                continue
            if tr.mean_conf() >= cfg.static_max_conf:
                continue
            if cfg.siglip2_clutter_gate:
                med_c = tr.median_clutter_score()
                if med_c is not None and med_c >= _BORDERLINE_STATIC_CLUTTER_THR:
                    continue
            b = np.asarray(tr.boxes[0], dtype=np.float64)
            if float(np.max(box_iou_matrix(b[None], static_boxes)[0])) >= (
                cfg.static_cluster_iou
            ):
                static[k] = True
    return static


SizeModel = tuple[float, float, float, float]  # slope, parent icpt, child icpt, sigma


def _fit_size_model(
    tracklets: list[Tracklet], assigned: dict[int, str]
) -> SizeModel | None:
    """Fit log(box height) = intercept[role] + slope * foot_y on labeled tracklets.

    The shared slope absorbs camera perspective (people further from the camera
    have their feet higher in the image and look smaller); the role intercepts
    capture that the parent is bigger than the child at the same place.

    Returns:
        ``(slope, parent_intercept, child_intercept, sigma)`` or ``None`` when
        either role has fewer than 20 labeled detections.
    """
    xs, ys, is_parent = [], [], []
    for k, role in assigned.items():
        for b in tracklets[k].boxes:
            h = float(b[3] - b[1])
            if h <= 1:
                continue
            xs.append(float(b[3]))
            ys.append(np.log(h))
            is_parent.append(role == "parent")
    is_parent_arr = np.asarray(is_parent)
    if is_parent_arr.sum() < 20 or (~is_parent_arr).sum() < 20:
        return None
    ys_arr = np.asarray(ys, dtype=float)
    design = np.column_stack([np.asarray(xs), is_parent_arr, ~is_parent_arr]).astype(
        float
    )
    coef, *_ = np.linalg.lstsq(design, ys_arr, rcond=None)
    slope = float(coef[0])
    if slope < 0.0:
        slope = 0.0
        a_p = float(np.mean(ys_arr[is_parent_arr]))
        a_c = float(np.mean(ys_arr[~is_parent_arr]))
        resid = ys_arr - np.where(is_parent_arr, a_p, a_c)
    else:
        a_p, a_c = float(coef[1]), float(coef[2])
        resid = ys_arr - design @ coef
    sigma = max(float(np.std(resid)), 0.1)
    return slope, a_p, a_c, sigma


def _size_llr(tr: Tracklet, model: SizeModel, cap: float = 3.0) -> np.ndarray:
    """Per-detection log-likelihood ratio parent vs child from box size."""
    slope, a_p, a_c, sigma = model
    boxes = np.asarray(tr.boxes)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    base = np.log(h) - slope * boxes[:, 3]
    llr = (-0.5 * ((base - a_p) / sigma) ** 2) + 0.5 * ((base - a_c) / sigma) ** 2
    return np.clip(llr, -cap, cap)


def _role_prototypes(
    tracklets: list[Tracklet], assigned: dict[int, str]
) -> dict[str, np.ndarray]:
    """Weighted mean appearance embedding of the tracklets holding each role."""
    protos: dict[str, np.ndarray] = {}
    for role in ROLES:
        members = [k for k, r in assigned.items() if r == role]
        if members:
            w = np.asarray([tracklets[k].weight for k in members])
            e = np.average(
                [tracklets[k].mean_emb() for k in members], axis=0, weights=w
            )
            protos[role] = e / (np.linalg.norm(e) + 1e-12)
    return protos


class _MaxFenwick:
    """Prefix-maximum Fenwick tree holding ``(value, payload)`` pairs."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.val = np.full(n + 1, -np.inf)
        self.arg = np.full(n + 1, -1, dtype=int)

    def update(self, i: int, value: float, payload: int) -> None:
        """Offer ``value`` at position ``i``."""
        i += 1
        while i <= self.n:
            if value > self.val[i]:
                self.val[i], self.arg[i] = value, payload
            i += i & -i

    def query(self, i: int) -> tuple[float, int]:
        """Max over positions ``0..i`` (inclusive); ``(-inf, -1)`` if empty."""
        best, arg = -np.inf, -1
        i += 1
        while i > 0:
            if self.val[i] > best:
                best, arg = self.val[i], int(self.arg[i])
            i -= i & -i
        return best, arg


def _best_chain(
    tracklets: list[Tracklet],
    node_weight: np.ndarray,
    times: np.ndarray,
    cfg: AssocConfig,
    frames: Sequence[FrameDetections] | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> list[int]:
    """Highest-scoring sequence of time-disjoint tracklets for one role.

    Dynamic programming over tracklets sorted by start. A chain may skip any
    tracklet and may contain long gaps (the person left the view). Consecutive
    members within ``continuity_gap_s`` that continue spatially earn
    ``continuity_bonus``; members within ``jump_window_s`` whose positions are
    implausibly far apart pay ``jump_penalty``.

    Args:
        tracklets: Candidate tracklets.
        node_weight: Reward for including each tracklet (``-inf`` forbids it).
        times: Timestamp per frame position.
        cfg: Association parameters.

    Returns:
        Indices of the chosen tracklets, in time order.
    """
    n = len(tracklets)
    if n == 0:
        return []
    starts = np.asarray([tr.frames[0] for tr in tracklets])
    ends = np.asarray([tr.frames[-1] for tr in tracklets])
    order = np.argsort(starts, kind="stable")
    near_s = max(cfg.continuity_gap_s, cfg.jump_window_s)
    tree = _MaxFenwick(len(times))
    dp = np.full(n, -np.inf)
    prev = np.full(n, -1, dtype=int)
    by_end: list[list[int]] = [[] for _ in range(len(times))]
    for j in order:
        if not np.isfinite(node_weight[j]):
            continue
        sj = int(starts[j])
        t_start = times[sj]
        # Far predecessors (ended more than near_s earlier): transition 0.
        far_cut = int(np.searchsorted(times, t_start - near_s, side="left")) - 1
        far_cut = min(far_cut, sj - 1)
        best, arg = tree.query(far_cut) if far_cut >= 0 else (-np.inf, -1)
        if best < 0:
            best, arg = 0.0, -1
        # Near predecessors: continuity bonus or jump penalty.
        first_box = np.asarray(tracklets[j].boxes[0])
        for pos in range(max(far_cut + 1, 0), sj):
            for i in by_end[pos]:
                gap = t_start - times[ends[i]]
                last_box = np.asarray(tracklets[i].boxes[-1])
                trans = 0.0
                crossed = frames is not None and _crosses_boundary(
                    frames, int(ends[i]), sj, exclusion_windows
                )
                if not crossed:
                    if gap <= cfg.continuity_gap_s and (
                        _box_iou_pair(last_box, first_box) > 0.1
                    ):
                        trans = cfg.continuity_bonus
                    elif gap <= cfg.jump_window_s:
                        c_i = (last_box[:2] + last_box[2:]) / 2
                        c_j = (first_box[:2] + first_box[2:]) / 2
                        height = max(
                            last_box[3] - last_box[1],
                            first_box[3] - first_box[1],
                            1.0,
                        )
                        if np.linalg.norm(c_i - c_j) > cfg.jump_max * height:
                            trans = -cfg.jump_penalty
                if dp[i] + trans > best:
                    best, arg = dp[i] + trans, i
        dp[j] = node_weight[j] + best
        prev[j] = arg
        by_end[int(ends[j])].append(int(j))
        tree.update(int(ends[j]), dp[j], int(j))
    j = int(np.argmax(dp))
    if not np.isfinite(dp[j]) or dp[j] <= 0:
        return []
    chain = []
    while j >= 0:
        chain.append(j)
        j = int(prev[j])
    return chain[::-1]


def _coverage_reward(tr: Tracklet) -> float:
    """Reward for covering a role with this tracklet: up to 1 per detection by confidence."""
    return float(np.sum(np.clip((np.asarray(tr.confs) - 0.1) / 0.2, -0.5, 1.0)))


def _center_cooccurring_evidence(
    tracklets: list[Tracklet],
    raw_per_det: list[np.ndarray],
    static: np.ndarray,
    cfg: AssocConfig,
) -> list[np.ndarray]:
    """Re-center same-sign raw evidence across co-occurring non-static tracklets.

    When both people change posture together (e.g., sitting down for storybook
    after a standing grocery block), both can receive negative raw size/appearance
    log-odds relative to the standing model. Centering same-sign co-occurring
    pairs around their shared midpoint recovers their true relative parent-vs-
    child ordering before clipping.
    """
    eligible = [
        (not bool(static[k]))
        and len(tr.frames) >= 5
        and tr.mean_conf() >= cfg.track_conf
        for k, tr in enumerate(tracklets)
    ]
    by_frame: dict[int, list[tuple[int, float, float]]] = {}
    for k, tr in enumerate(tracklets):
        if not eligible[k]:
            continue
        scores = raw_per_det[k]
        for idx, pos in enumerate(tr.frames):
            by_frame.setdefault(pos, []).append(
                (k, float(scores[idx]), float(tr.confs[idx]))
            )

    adjusted: list[np.ndarray] = [arr.copy() for arr in raw_per_det]
    for k, tr in enumerate(tracklets):
        if not eligible[k]:
            continue
        self_co: list[float] = []
        other_co: list[float] = []
        scores = raw_per_det[k]
        for idx, pos in enumerate(tr.frames):
            entries = by_frame.get(pos)
            if not entries or len(entries) < 2:
                continue
            best_other_score: float | None = None
            best_other_conf = -1.0
            for ok, osc, oconf in entries:
                if ok == k:
                    continue
                if oconf > best_other_conf:
                    best_other_conf = oconf
                    best_other_score = osc
            if best_other_score is not None:
                self_co.append(float(scores[idx]))
                other_co.append(best_other_score)
        min_co = max(5, int(0.05 * len(tr.frames)))
        if len(self_co) < min_co:
            continue
        mean_self = float(np.mean(self_co))
        mean_other = float(np.mean(other_co))
        if (mean_self < 0.0 and mean_other < 0.0) or (
            mean_self > 0.0 and mean_other > 0.0
        ):
            mid = 0.5 * (mean_self + mean_other)
            adjusted[k] = scores - mid
    return adjusted


def _role_node_weights(
    tracklets: list[Tracklet],
    coverage: np.ndarray,
    evidence: np.ndarray,
    static: np.ndarray,
    forced: dict[int, str],
    other_chain: Sequence[int],
    role: str,
    cfg: AssocConfig,
) -> np.ndarray:
    """Compute DP node weights for ``role`` given ``other_chain``."""
    sign = 1.0 if role == "parent" else -1.0
    other_frames = {pos for k in other_chain for pos in tracklets[k].frames}
    if other_frames:
        overlap = np.asarray(
            [
                sum(pos in other_frames for pos in tr.frames) / len(tr.frames)
                for tr in tracklets
            ],
            dtype=float,
        )
    else:
        overlap = np.zeros(len(tracklets), dtype=float)
    discount = 1.0 - cfg.cooccur_discount * overlap
    signed_ev = sign * evidence * discount
    # Cap negative evidence so long unbroken seated tracklets are not driven
    # negative and abandoned to the opposite role.
    neg_floor = -cfg.max_neg_evidence_frac * np.maximum(coverage, 0.0)
    capped_ev = np.where(
        (coverage > 0.0) & (signed_ev < neg_floor),
        neg_floor,
        signed_ev,
    )
    weight = coverage + capped_ev
    if other_chain:
        weight[list(other_chain)] = -np.inf
    for k, r in forced.items():
        if not static[k]:
            weight[k] = 1e6 if r == role else -np.inf
    # Static clutter is always forbidden and can never be overridden by forced.
    weight[static] = -np.inf
    return weight


def _chain_transition_score(
    chain: Sequence[int],
    tracklets: list[Tracklet],
    times: np.ndarray,
    cfg: AssocConfig,
    frames: Sequence[FrameDetections] | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> float:
    """Exact transition score (continuity bonuses / jump penalties) along ``chain``."""
    if len(chain) < 2:
        return 0.0
    total = 0.0
    for i, j in zip(chain, chain[1:]):
        end_i = tracklets[i].frames[-1]
        start_j = tracklets[j].frames[0]
        if frames is not None and _crosses_boundary(
            frames, end_i, start_j, exclusion_windows
        ):
            continue
        gap = float(times[start_j] - times[end_i])
        last_box = np.asarray(tracklets[i].boxes[-1])
        first_box = np.asarray(tracklets[j].boxes[0])
        if gap <= cfg.continuity_gap_s and _box_iou_pair(last_box, first_box) > 0.1:
            total += cfg.continuity_bonus
        elif gap <= cfg.jump_window_s:
            c_i = (last_box[:2] + last_box[2:]) / 2
            c_j = (first_box[:2] + first_box[2:]) / 2
            height = max(
                float(last_box[3] - last_box[1]),
                float(first_box[3] - first_box[1]),
                1.0,
            )
            if float(np.linalg.norm(c_i - c_j)) > cfg.jump_max * height:
                total -= cfg.jump_penalty
    return total


def _joint_chains_objective(
    chain_p: Sequence[int],
    chain_c: Sequence[int],
    tracklets: list[Tracklet],
    coverage: np.ndarray,
    evidence: np.ndarray,
    static: np.ndarray,
    forced: dict[int, str],
    times: np.ndarray,
    cfg: AssocConfig,
    frames: Sequence[FrameDetections] | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> float:
    """Order-symmetric total joint objective for a ``(parent, child)`` chain pair."""
    w_p = _role_node_weights(
        tracklets, coverage, evidence, static, forced, chain_c, "parent", cfg
    )
    w_c = _role_node_weights(
        tracklets, coverage, evidence, static, forced, chain_p, "child", cfg
    )
    score_p = float(sum(w_p[k] for k in chain_p)) + _chain_transition_score(
        chain_p,
        tracklets,
        times,
        cfg,
        frames=frames,
        exclusion_windows=exclusion_windows,
    )
    score_c = float(sum(w_c[k] for k in chain_c)) + _chain_transition_score(
        chain_c,
        tracklets,
        times,
        cfg,
        frames=frames,
        exclusion_windows=exclusion_windows,
    )
    return score_p + score_c


def _refine_candidate_pair(
    cand: dict[str, list[int]],
    tracklets: list[Tracklet],
    coverage: np.ndarray,
    evidence: np.ndarray,
    static: np.ndarray,
    forced: dict[int, str],
    times: np.ndarray,
    cfg: AssocConfig,
    frames: Sequence[FrameDetections] | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> tuple[dict[str, list[int]], float]:
    """Move non-overlapping opposite-evidence tracklets if doing so raises joint score."""
    cur = {"parent": list(cand["parent"]), "child": list(cand["child"])}
    best_obj = _joint_chains_objective(
        cur["parent"],
        cur["child"],
        tracklets,
        coverage,
        evidence,
        static,
        forced,
        times,
        cfg,
        frames=frames,
        exclusion_windows=exclusion_windows,
    )
    improved = True
    while improved:
        improved = False
        for role in ROLES:
            other = "child" if role == "parent" else "parent"
            sign = 1.0 if role == "parent" else -1.0
            other_frames = {pos for k in cur[other] for pos in tracklets[k].frames}
            for k in list(cur[role]):
                if k in forced or sign * evidence[k] >= 0.0:
                    continue
                if any(pos in other_frames for pos in tracklets[k].frames):
                    continue
                next_role = [idx for idx in cur[role] if idx != k]
                next_other = sorted(
                    cur[other] + [k], key=lambda idx: tracklets[idx].frames[0]
                )
                trial = {role: next_role, other: next_other}
                trial_obj = _joint_chains_objective(
                    trial["parent"],
                    trial["child"],
                    tracklets,
                    coverage,
                    evidence,
                    static,
                    forced,
                    times,
                    cfg,
                    frames=frames,
                    exclusion_windows=exclusion_windows,
                )
                if trial_obj > best_obj + 1e-9:
                    cur = trial
                    best_obj = trial_obj
                    other_frames.update(tracklets[k].frames)
                    improved = True
    return cur, best_obj


def _solve_symmetric_chains(
    tracklets: list[Tracklet],
    coverage: np.ndarray,
    evidence: np.ndarray,
    static: np.ndarray,
    forced: dict[int, str],
    times: np.ndarray,
    cfg: AssocConfig,
    frames: Sequence[FrameDetections] | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> dict[str, list[int]]:
    """Evaluate both ``(parent, child)`` and ``(child, parent)`` solves; pick best."""
    forced_chains: dict[str, list[int]] = {
        r: [k for k, v in forced.items() if v == r and not static[k]] for r in ROLES
    }
    best_pair: dict[str, list[int]] | None = None
    best_score = -np.inf
    for first_role, second_role in (("parent", "child"), ("child", "parent")):
        w1 = _role_node_weights(
            tracklets,
            coverage,
            evidence,
            static,
            forced,
            forced_chains[second_role],
            first_role,
            cfg,
        )
        c1 = _best_chain(
            tracklets,
            w1,
            times,
            cfg,
            frames=frames,
            exclusion_windows=exclusion_windows,
        )
        w2 = _role_node_weights(
            tracklets,
            coverage,
            evidence,
            static,
            forced,
            c1,
            second_role,
            cfg,
        )
        c2 = _best_chain(
            tracklets,
            w2,
            times,
            cfg,
            frames=frames,
            exclusion_windows=exclusion_windows,
        )
        cand, score = _refine_candidate_pair(
            {first_role: c1, second_role: c2},
            tracklets,
            coverage,
            evidence,
            static,
            forced,
            times,
            cfg,
            frames=frames,
            exclusion_windows=exclusion_windows,
        )
        if best_pair is None or score > best_score + 1e-9:
            best_pair = cand
            best_score = score
    assert best_pair is not None
    return best_pair


def _build_initial_tracklets(
    frames: Sequence[FrameDetections],
    cfg: AssocConfig,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> tuple[list[np.ndarray], list[Tracklet]]:
    """Dedup frames and build strong + persistent faint tracklets."""
    times = np.asarray([f.timestamp_s for f in frames], dtype=float)
    kept = [
        (
            np.asarray([], dtype=int)
            if exclusion_windows and _is_in_exclusion(f.timestamp_s, exclusion_windows)
            else dedup_frame(f, cfg)
        )
        for f in frames
    ]
    strong = [k[f.conf[k] >= cfg.track_conf] for f, k in zip(frames, kept)]
    faint = [k[f.conf[k] < cfg.track_conf] for f, k in zip(frames, kept)]
    tracklets = build_tracklets(
        frames, cfg, strong, exclusion_windows=exclusion_windows
    )
    tracklets += [
        tr
        for tr in build_tracklets(
            frames, cfg, faint, exclusion_windows=exclusion_windows
        )
        if times[tr.frames[-1]] - times[tr.frames[0]] >= cfg.min_faint_s
    ]
    return kept, tracklets


def associate_two_people(
    frames: Sequence[FrameDetections],
    anchors: Sequence[AnchorBoxes],
    cfg: AssocConfig | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> pd.DataFrame:
    """Assign parent/child identities to detections across a whole recording.

    After building tracklets and applying anchor labels, each role is solved
    via symmetric joint-order dynamic programming over time-disjoint tracklets
    (:func:`_solve_symmetric_chains`). A tracklet's reward combines detection
    confidence with parent-vs-child evidence from appearance (relative to the
    role prototypes) and box size (a per-camera perspective model). Both
    ``(parent, child)`` and ``(child, parent)`` solve orders are evaluated each
    round and the assignment with higher total joint objective is selected.

    Args:
        frames: Per-frame candidate detections, in time order.
        anchors: Human parent/child boxes on some frames (may be empty).
        cfg: Association parameters.
        exclusion_windows: Optional ``(start_s, end_s)`` exclusion spans that
            must not be bridged or filled.

    Returns:
        One row per assigned detection with columns ``frame_idx``,
        ``timestamp_s``, ``role``, ``x1``, ``y1``, ``x2``, ``y2``, ``conf``,
        ``det_index`` (index into that frame's detection arrays) and
        ``filled`` (True when the row came from gap filling).
    """
    cfg = cfg or AssocConfig()
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    times = np.asarray([f.timestamp_s for f in frames], dtype=float)
    kept, tracklets = _build_initial_tracklets(
        frames, cfg, exclusion_windows=exclusion_windows
    )
    if not tracklets:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    tracklets = _split_at_identity_changes(tracklets, cfg)
    votes = _anchor_votes(frames, tracklets, anchors, cfg)
    tracklets, forced = _split_conflicting(tracklets, votes)
    if cfg.anchor_force_s is not None and forced:
        votes = _anchor_votes(frames, tracklets, anchors, cfg)
        tracklets, forced = _localize_anchor_labels(
            tracklets,
            votes,
            times,
            cfg.anchor_force_s,
            frames=frames,
            exclusion_windows=exclusion_windows,
            max_step_gap_s=cfg.max_gap_s,
            change_window=cfg.change_window,
        )
    if not tracklets:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    static = _detect_static_clutter_mask(tracklets, times, cfg)
    # Never let human anchor votes force a detected static background object.
    forced = {k: r for k, r in forced.items() if not static[k]}
    labels = dict(forced) if forced else _seed_without_anchors(tracklets, static=static)

    coverage = np.asarray([_coverage_reward(tr) for tr in tracklets])
    chains: dict[str, list[int]] = {
        r: [k for k, v in forced.items() if v == r] for r in ROLES
    }
    evidence = np.zeros(len(tracklets))
    for _ in range(cfg.chain_rounds):
        protos = _role_prototypes(tracklets, labels)
        size_model = _fit_size_model(tracklets, labels)
        raw_per_det: list[np.ndarray] = []
        for tr in tracklets:
            per_det = np.zeros(len(tr.frames), dtype=float)
            if len(protos) == 2:
                emb = tr.mean_emb()
                per_det += cfg.app_scale * float(
                    emb @ protos["parent"] - emb @ protos["child"]
                )
            if size_model is not None:
                per_det += cfg.size_weight * _size_llr(tr, size_model, cap=15.0)
            raw_per_det.append(per_det)
        centered = _center_cooccurring_evidence(tracklets, raw_per_det, static, cfg)
        evidence = np.asarray(
            [
                cfg.evidence_weight * float(np.sum(np.clip(per_det, -3.0, 3.0)))
                for per_det in centered
            ],
            dtype=float,
        )
        chains = _solve_symmetric_chains(
            tracklets,
            coverage,
            evidence,
            static,
            forced,
            times,
            cfg,
            frames=frames,
            exclusion_windows=exclusion_windows,
        )
        labels = {k: r for r in ROLES for k in chains[r]}

    occupied: dict[str, dict[int, tuple[int, int]]] = {r: {} for r in ROLES}
    for role in ROLES:
        for k in chains[role]:
            for i, pos in enumerate(tracklets[k].frames):
                occupied[role].setdefault(pos, (k, i))

    # Rescue: a confident tracklet left out of both chains still fills a role
    # that is free for most of its frames (evidence picks when both are free).
    in_chain = {k for r in ROLES for k in chains[r]}
    rescue = sorted(
        (
            k
            for k, tr in enumerate(tracklets)
            if k not in in_chain and not static[k] and tr.mean_conf() >= cfg.rescue_conf
        ),
        key=lambda k: -tracklets[k].weight,
    )
    for k in rescue:
        tr = tracklets[k]
        free = {
            r: sum(pos not in occupied[r] for pos in tr.frames) / len(tr.frames)
            for r in ROLES
        }
        options = [r for r in ROLES if free[r] >= 1 - cfg.max_overlap_frac]
        if not options:
            continue
        if len(options) == 2:
            role = "parent" if evidence[k] >= 0 else "child"
        else:
            role = options[0]
        for i, pos in enumerate(tr.frames):
            occupied[role].setdefault(pos, (k, i))

    rows: list[dict] = []
    used: dict[int, set[int]] = {}
    for role in ROLES:
        for pos, (k, i) in occupied[role].items():
            tr = tracklets[k]
            det = tr.dets[i]
            if det in used.setdefault(pos, set()):
                continue  # one detection cannot hold both roles
            used[pos].add(det)
            rows.append(_row(frames[pos], role, tr.boxes[i], tr.confs[i], det, False))

    rows += _fill_gaps(
        frames,
        kept,
        occupied,
        tracklets,
        used,
        cfg,
        exclusion_windows=exclusion_windows,
    )
    out = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    return out.sort_values(["frame_idx", "role"]).reset_index(drop=True)


def _row(
    frame: FrameDetections,
    role: str,
    box: np.ndarray,
    conf: float,
    det: int,
    filled: bool,
) -> dict:
    return {
        "frame_idx": frame.frame_idx,
        "timestamp_s": frame.timestamp_s,
        "role": role,
        "x1": float(box[0]),
        "y1": float(box[1]),
        "x2": float(box[2]),
        "y2": float(box[3]),
        "conf": float(conf),
        "det_index": int(det),
        "filled": filled,
    }


def _fill_gaps(
    frames: Sequence[FrameDetections],
    kept: Sequence[np.ndarray],
    occupied: dict[str, dict[int, tuple[int, int]]],
    tracklets: list[Tracklet],
    used: dict[int, set[int]],
    cfg: AssocConfig,
    exclusion_windows: Sequence[tuple[float, float]] = (),
) -> list[dict]:
    """Fill short gaps in each role with faint detections on the interpolated path."""
    rows: list[dict] = []
    for role in ROLES:
        positions = sorted(occupied[role])
        for p0, p1 in zip(positions, positions[1:]):
            if p1 - p0 < 2:
                continue
            if _crosses_boundary(frames, p0, p1, exclusion_windows):
                continue
            t0, t1 = frames[p0].timestamp_s, frames[p1].timestamp_s
            if t1 - t0 > cfg.fill_max_gap_s:
                continue
            k0, i0 = occupied[role][p0]
            k1, i1 = occupied[role][p1]
            b0, b1 = np.asarray(tracklets[k0].boxes[i0]), np.asarray(
                tracklets[k1].boxes[i1]
            )
            for pos in range(p0 + 1, p1):
                frame = frames[pos]
                cand = [d for d in kept[pos] if d not in used.setdefault(pos, set())]
                if not cand:
                    continue
                alpha = (frame.timestamp_s - t0) / max(t1 - t0, 1e-9)
                interp = (1 - alpha) * b0 + alpha * b1
                iou = box_iou_matrix(interp[None], frame.boxes[cand])[0]
                j = int(np.argmax(iou))
                if iou[j] < cfg.fill_iou:
                    continue
                det = int(cand[j])
                used[pos].add(det)
                rows.append(
                    _row(frame, role, frame.boxes[det], frame.conf[det], det, True)
                )
    return rows


# ---------------------------------------------------------------------------
# Pipeline integration: detection cache -> parent/child CSVs
# ---------------------------------------------------------------------------

ROLE_TRACK_ID = {"parent": 0, "child": 1}
TRACK_COLUMNS = [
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
POSE_COLUMNS = [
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


def anchors_from_portal_labels(
    labels: Sequence[dict], tracks: pd.DataFrame
) -> list[AnchorBoxes]:
    """Convert portal anchor labels (track ids) into parent/child boxes.

    Args:
        labels: Entries of the portal's ``anchors.json``: ``frame_idx`` plus
            ``parent_track_id``/``child_track_id``, or ``skipped``.
        tracks: The ``tracks_2d.csv`` the labels refer to.

    Returns:
        One :class:`AnchorBoxes` per usable, non-skipped label.
    """
    by_key = {
        (int(r.frame_idx), int(r.track_id)): r for r in tracks.itertuples(index=False)
    }
    anchors: list[AnchorBoxes] = []
    for entry in labels:
        if entry.get("skipped"):
            continue
        raw_frame = entry.get("frame_idx")
        raw_pid = entry.get("parent_track_id")
        raw_cid = entry.get("child_track_id")
        if raw_frame is None or raw_pid is None or raw_cid is None:
            continue
        frame = int(raw_frame)
        parent = by_key.get((frame, int(raw_pid)))
        child = by_key.get((frame, int(raw_cid)))
        if parent is None or child is None:
            continue
        anchors.append(
            AnchorBoxes(
                timestamp_s=float(parent.timestamp_s),
                parent_box=(
                    parent.bbox_x1,
                    parent.bbox_y1,
                    parent.bbox_x2,
                    parent.bbox_y2,
                ),
                child_box=(child.bbox_x1, child.bbox_y1, child.bbox_x2, child.bbox_y2),
            )
        )
    return anchors


def assignment_to_tables(
    assign: pd.DataFrame, frames: Sequence[FrameDetections]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn an association result into ``tracks_2d`` and ``pose_3d`` tables.

    Args:
        assign: Output of :func:`associate_two_people` run on ``frames``.
        frames: The per-frame detections the association used.

    Returns:
        ``(tracks, pose)`` with the pipeline's CSV schemas; ``track_id`` is 0
        for the parent and 1 for the child.
    """
    n = len(assign)
    if n == 0:
        return (
            pd.DataFrame(columns=TRACK_COLUMNS),
            pd.DataFrame(columns=POSE_COLUMNS),
        )

    frame_idx = assign["frame_idx"].to_numpy()
    timestamp_s = assign["timestamp_s"].to_numpy()
    role = assign["role"].to_numpy()
    track_id = np.fromiter((ROLE_TRACK_ID[r] for r in role), dtype=np.int64, count=n)
    order = np.lexsort((track_id, frame_idx))

    frame_idx = frame_idx[order]
    timestamp_s = timestamp_s[order]
    role = role[order]
    track_id = track_id[order]
    det_index = assign["det_index"].to_numpy(dtype=np.int64)[order]

    tracks = pd.DataFrame(
        {
            "frame_idx": frame_idx,
            "timestamp_s": timestamp_s,
            "track_id": track_id,
            "track_label": role,
            "bbox_x1": assign["x1"].to_numpy()[order],
            "bbox_y1": assign["y1"].to_numpy()[order],
            "bbox_x2": assign["x2"].to_numpy()[order],
            "bbox_y2": assign["y2"].to_numpy()[order],
            "track_confidence": assign["conf"].to_numpy()[order],
        },
        columns=TRACK_COLUMNS,
    )

    by_frame = {f.frame_idx: f.keypoints for f in frames}
    kps_list = [
        by_frame[int(fidx)][int(didx)] for fidx, didx in zip(frame_idx, det_index)
    ]
    kps_stacked = np.stack(kps_list, axis=0)  # (n, K, 3)
    n_kps = kps_stacked.shape[1]
    kp_names = np.tile(np.array([f"kp_{k:03d}" for k in range(n_kps)], dtype=object), n)
    flat_kps = kps_stacked.reshape(-1, 3)

    pose = pd.DataFrame(
        {
            "frame_idx": np.repeat(frame_idx, n_kps),
            "timestamp_s": np.repeat(timestamp_s, n_kps),
            "track_id": np.repeat(track_id, n_kps),
            "track_label": np.repeat(role, n_kps),
            "keypoint_name": kp_names,
            "x_m": flat_kps[:, 0],
            "y_m": flat_kps[:, 1],
            "z_m": np.zeros(n * n_kps, dtype=np.float64),
            "keypoint_confidence": flat_kps[:, 2],
        },
        columns=POSE_COLUMNS,
    )
    return tracks, pose


def summarize_assignment(assign: pd.DataFrame, n_frames: int, n_anchors: int) -> dict:
    """Plain-language coverage summary for logs and the results zip."""
    if len(assign):
        roles = assign.groupby("frame_idx")["role"].nunique()
        per_role = assign["role"].value_counts().to_dict()
        both = int((roles >= 2).sum())
        filled = int(assign["filled"].sum())
    else:
        per_role, both, filled = {}, 0, 0
    return {
        "frames": int(n_frames),
        "anchors_used": int(n_anchors),
        "frames_with_parent": int(per_role.get("parent", 0)),
        "frames_with_child": int(per_role.get("child", 0)),
        "frames_with_both": both,
        "share_with_both": both / n_frames if n_frames else 0.0,
        "gap_filled_rows": filled,
    }


def _select_tracklet_clutter_samples(
    tracklets: Sequence[Tracklet],
    max_crops_per_tracklet: int = 9,
) -> tuple[dict[int, list[int]], list[list[tuple[int, int]]]]:
    """Select up to ``max_crops_per_tracklet`` evenly spaced ``(pos, det)`` samples per tracklet.

    Returns:
        ``(per_frame_dets, tracklet_samples)`` where ``per_frame_dets`` maps
        frame list position -> sorted unique detection indices to score, and
        ``tracklet_samples[k]`` lists the sampled ``(pos, det)`` pairs for
        ``tracklets[k]``.
    """
    per_frame_sets: dict[int, set[int]] = {}
    tracklet_samples: list[list[tuple[int, int]]] = []
    limit = max(1, int(max_crops_per_tracklet))
    for tr in tracklets:
        n = len(tr.frames)
        if n == 0:
            tracklet_samples.append([])
            continue
        if n <= limit:
            local_idxs = list(range(n))
        else:
            raw = np.linspace(0, n - 1, limit)
            local_idxs = sorted({int(round(float(x))) for x in raw})
        samples: list[tuple[int, int]] = []
        for idx in local_idxs:
            pos = int(tr.frames[idx])
            det = int(tr.dets[idx])
            samples.append((pos, det))
            per_frame_sets.setdefault(pos, set()).add(det)
        tracklet_samples.append(samples)
    per_frame_dets = {pos: sorted(dets) for pos, dets in sorted(per_frame_sets.items())}
    return per_frame_dets, tracklet_samples


def _prefetch_images_bgr(
    paths: Sequence[Path],
    *,
    num_workers: int = 8,
) -> list[np.ndarray | None]:
    """Decode a batch of JPEG paths in parallel using ``cv2.imread``."""
    import cv2

    if not paths:
        return []

    def _read_one(p: Path) -> np.ndarray | None:
        return cv2.imread(str(p))

    workers = max(1, min(int(num_workers), len(paths)))
    if workers == 1:
        return [_read_one(p) for p in paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_read_one, paths))


def _apply_siglip2_to_frames(
    frames: Sequence[FrameDetections],
    frames_dir: str | Path,
    *,
    reid_model: str = "osnet",
    siglip2_model: str = "google/siglip2-base-patch16-naflex",
    clutter_bank_thr: float = 0.25,
    compute_clutter: bool = False,
    device: str = "auto",
    max_clutter_crops_per_tracklet: int = 9,
    batch_size: int = 32,
    num_workers: int = 8,
    assoc_cfg: AssocConfig | None = None,
    exclusion_windows: Sequence[tuple[float, float]] = (),
    backend: Any | None = None,
) -> None:
    """Attach SigLIP 2 embeddings and/or clutter scores to loaded frames.

    When only clutter gating is requested (``reid_model == "osnet"`` and
    ``compute_clutter=True``) and ``max_clutter_crops_per_tracklet > 0``
    (default ``9``), conservative tracklets are built first and only up to
    ``max_clutter_crops_per_tracklet`` evenly spaced detections per tracklet
    are decoded (8-thread JPEG prefetch) and scored in batched SigLIP 2 calls
    (``batch_size=32``), propagating each tracklet's median score across its
    detections. Pass ``max_clutter_crops_per_tracklet=0`` (or use
    ``reid_model in ("siglip2", "hybrid")``) to score every frame in batched
    mode with 8-thread JPEG prefetch.
    """
    fdir = Path(frames_dir)
    index_path = fdir / "frame_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(
            f"SigLIP 2 scoring requested but frame index is missing: {index_path}"
        )
    idx_df = pd.read_csv(index_path)
    name_by_idx = dict(zip(idx_df["frame_idx"].astype(int), idx_df["image_name"]))

    if backend is None:
        from video_inference.device import resolve_device
        from video_inference.siglip2_reid import SigLIP2Backend

        resolved = resolve_device(device)
        if resolved == "cuda":
            resolved = "cuda:0"
        backend = SigLIP2Backend(
            siglip2_model,
            device=resolved,
            half=resolved.startswith("cuda"),
            clutter_bank_thr=clutter_bank_thr,
        )

    combine_fn = None
    if reid_model == "hybrid":
        from video_inference.siglip2_reid import combine_hybrid_embeddings

        combine_fn = combine_hybrid_embeddings

    pad_frac = 0.10 if compute_clutter else 0.0
    step = max(1, int(batch_size))

    # Fast tracklet-subsampled clutter-only path (~138x faster than 1-frame loop).
    if (
        compute_clutter
        and reid_model == "osnet"
        and int(max_clutter_crops_per_tracklet) > 0
    ):
        for frame in frames:
            frame.clutter_scores = np.full(len(frame.boxes), np.nan, dtype=np.float32)
        if not frames:
            return
        cfg = assoc_cfg or AssocConfig(
            siglip2_clutter_gate=True,
            clutter_bank_thr=clutter_bank_thr,
            max_clutter_crops_per_tracklet=int(max_clutter_crops_per_tracklet),
        )
        _, tracklets = _build_initial_tracklets(
            frames, cfg, exclusion_windows=exclusion_windows
        )
        if not tracklets:
            return
        per_frame_dets, tracklet_samples = _select_tracklet_clutter_samples(
            tracklets, max_crops_per_tracklet=int(max_clutter_crops_per_tracklet)
        )
        # Filter to frames with an image path on disk.
        frame_items: list[tuple[int, Path, list[int]]] = []
        for pos, dets in per_frame_dets.items():
            img_name = name_by_idx.get(int(frames[pos].frame_idx))
            if img_name is None or not dets:
                continue
            frame_items.append((pos, fdir / img_name, dets))

        scored_values: dict[tuple[int, int], float] = {}
        chunk_frames = max(step, 32)
        for start in range(0, len(frame_items), chunk_frames):
            chunk = frame_items[start : start + chunk_frames]
            decoded = _prefetch_images_bgr(
                [item[1] for item in chunk], num_workers=num_workers
            )
            valid_imgs: list[np.ndarray] = []
            valid_boxes: list[np.ndarray] = []
            valid_refs: list[tuple[int, list[int]]] = []
            for (pos, _, dets), img in zip(chunk, decoded):
                if img is None:
                    continue
                valid_imgs.append(img)
                valid_boxes.append(frames[pos].boxes[dets])
                valid_refs.append((pos, dets))
            if not valid_imgs:
                continue
            scores = backend.score_crops(
                valid_imgs,
                valid_boxes,
                pad_frac=pad_frac,
                batch_size=step,
            )
            p_bank = np.asarray(scores.p_person_bank, dtype=np.float32)
            cursor = 0
            for pos, dets in valid_refs:
                n_d = len(dets)
                slice_scores = p_bank[cursor : cursor + n_d]
                cursor += n_d
                for det, val in zip(dets, slice_scores):
                    fval = float(val)
                    scored_values[(pos, det)] = fval
                    assert frames[pos].clutter_scores is not None
                    frames[pos].clutter_scores[det] = fval

        # Propagate each tracklet's sampled median across its unscored frames so
        # subsequent splits preserve the exact tracklet clutter score.
        for tr, samples in zip(tracklets, tracklet_samples):
            vals = [
                scored_values[key]
                for key in samples
                if key in scored_values and np.isfinite(scored_values[key])
            ]
            if not vals:
                continue
            med_val = float(np.median(vals))
            for pos, det in zip(tr.frames, tr.dets):
                if (pos, det) not in scored_values:
                    cs = frames[pos].clutter_scores
                    if cs is not None and not np.isfinite(cs[det]):
                        cs[det] = med_val
        return

    # Full-frame batched path (reid_model in ("siglip2", "hybrid") or max_crops==0).
    work_items: list[tuple[int, Path]] = []
    for pos, frame in enumerate(frames):
        if len(frame.boxes) == 0:
            if compute_clutter:
                frame.clutter_scores = np.zeros((0,), dtype=np.float32)
            continue
        img_name = name_by_idx.get(int(frame.frame_idx))
        if img_name is None:
            continue
        work_items.append((pos, fdir / img_name))

    chunk_frames = max(step, 32)
    for start in range(0, len(work_items), chunk_frames):
        chunk = work_items[start : start + chunk_frames]
        decoded = _prefetch_images_bgr(
            [item[1] for item in chunk], num_workers=num_workers
        )
        valid_imgs = []
        valid_boxes = []
        valid_positions: list[int] = []
        for (pos, _), img in zip(chunk, decoded):
            if img is None:
                continue
            valid_imgs.append(img)
            valid_boxes.append(frames[pos].boxes)
            valid_positions.append(pos)
        if not valid_imgs:
            continue
        scores = backend.score_crops(
            valid_imgs,
            valid_boxes,
            pad_frac=pad_frac,
            batch_size=step,
        )
        cursor = 0
        for pos in valid_positions:
            frame = frames[pos]
            n_b = len(frame.boxes)
            sl = slice(cursor, cursor + n_b)
            cursor += n_b
            if compute_clutter:
                frame.clutter_scores = np.asarray(
                    scores.p_person_bank[sl], dtype=np.float32
                )
            if reid_model == "siglip2":
                frame.embeddings = np.asarray(scores.embeddings[sl], dtype=np.float32)
            elif reid_model == "hybrid" and combine_fn is not None:
                frame.embeddings = combine_fn(frame.embeddings, scores.embeddings[sl])


def build_arg_parser() -> Any:
    """Build the CLI argument parser for ``video-assoc`` / ``offline_assoc``."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Label the parent and the child across a whole recording."
    )
    parser.add_argument("--camera-dir", type=Path, required=True)
    parser.add_argument("--cache", default="intermediate/detections.npz")
    parser.add_argument(
        "--anchors-json",
        type=Path,
        default=None,
        help="Portal anchor labels. Without them, the taller person is the parent.",
    )
    parser.add_argument(
        "--anchor-tracks",
        default="tracks_2d.csv",
        help="Tracks CSV that the anchor track ids refer to.",
    )
    parser.add_argument("--tracks-output", default="tracks_2d_filtered.csv")
    parser.add_argument("--pose-output", default="pose_3d_filtered.csv")
    parser.add_argument("--summary-output", default="two_person_summary.json")
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device for SigLIP 2 scoring (auto, cpu, cuda, cuda:0, cuda:1).",
    )
    parser.add_argument(
        "--reid-model",
        choices=("osnet", "siglip2", "hybrid"),
        default="osnet",
        help="Opt-in ReID representation (default: osnet from cache).",
    )
    parser.add_argument(
        "--siglip2-clutter-gate",
        action="store_true",
        default=False,
        help="Opt-in SigLIP 2 4-negative clutter bank gate.",
    )
    parser.add_argument(
        "--siglip2-model",
        default="google/siglip2-base-patch16-naflex",
        help="Local path or HF ID for SigLIP 2 NaFlex when --reid-model!=osnet or --siglip2-clutter-gate.",
    )
    parser.add_argument(
        "--clutter-bank-thr",
        type=float,
        default=0.25,
        help="SigLIP 2 clutter bank probability threshold (default: 0.25).",
    )
    parser.add_argument(
        "--max-clutter-crops-per-tracklet",
        type=int,
        default=9,
        help="Max evenly spaced frames per tracklet scored for SigLIP 2 clutter gating (0 = all frames; default: 9).",
    )
    parser.add_argument(
        "--session-config",
        type=Path,
        default=None,
        help="Optional session_config.json for per-camera extra_person_windows.",
    )
    parser.add_argument(
        "--camera-id",
        default=None,
        help="Camera identifier inside session_config.json (default: camera-dir name).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Assign parent/child identities from a camera's detection cache.

    Reads ``intermediate/detections.npz`` (written by the ``offline`` tracker
    backend), optionally the colleague's anchor labels, and writes parent/child
    tracks and poses (``track_id`` 0 = parent, 1 = child).
    """
    import json

    from video_inference.detection_cache import DetCache

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    camera_dir = args.camera_dir
    cache_path = camera_dir / args.cache
    if not cache_path.exists():
        raise SystemExit(
            f"No detection cache at {cache_path}. Run pose inference with "
            "--tracker-backend offline first."
        )
    cache = DetCache.load(cache_path)
    frames = cache.to_frames()
    frame_index_csv = camera_dir / "frames" / "frame_index.csv"
    if all(f.window_name is None for f in frames) and frame_index_csv.exists():
        fi_df = pd.read_csv(frame_index_csv)
        if "window_name" in fi_df.columns and "frame_idx" in fi_df.columns:
            win_by_idx = dict(
                zip(
                    fi_df["frame_idx"].astype(int),
                    fi_df["window_name"].fillna("").astype(str),
                )
            )
            for f in frames:
                if f.frame_idx in win_by_idx:
                    f.window_name = win_by_idx[f.frame_idx]

    exclusion_windows: list[tuple[float, float]] = []
    if args.session_config is not None and args.session_config.exists():
        from gaze_analysis.config import load_session_config

        session_cfg = load_session_config(args.session_config)
        cam_id = args.camera_id or camera_dir.name
        exclusion_windows = [
            (w.start_s, w.end_s)
            for w in session_cfg.extra_person_windows_for_camera(cam_id)
        ]

    assoc_cfg = AssocConfig(
        siglip2_clutter_gate=args.siglip2_clutter_gate,
        clutter_bank_thr=args.clutter_bank_thr,
        max_clutter_crops_per_tracklet=args.max_clutter_crops_per_tracklet,
    )
    if args.reid_model in ("siglip2", "hybrid") or (
        args.siglip2_clutter_gate and cache.clutter_scores is None
    ):
        _apply_siglip2_to_frames(
            frames,
            camera_dir / "frames",
            reid_model=args.reid_model,
            siglip2_model=args.siglip2_model,
            clutter_bank_thr=args.clutter_bank_thr,
            compute_clutter=args.siglip2_clutter_gate,
            device=args.device,
            max_clutter_crops_per_tracklet=args.max_clutter_crops_per_tracklet,
            assoc_cfg=assoc_cfg,
            exclusion_windows=exclusion_windows,
        )
    anchors: list[AnchorBoxes] = []
    if args.anchors_json is not None and args.anchors_json.exists():
        labels = json.loads(args.anchors_json.read_text(encoding="utf-8"))
        tracks = pd.read_csv(camera_dir / args.anchor_tracks)
        anchors = anchors_from_portal_labels(labels, tracks)
    assign = associate_two_people(
        frames, anchors, assoc_cfg, exclusion_windows=exclusion_windows
    )
    tracks_df, pose_df = assignment_to_tables(assign, frames)
    tracks_df.to_csv(camera_dir / args.tracks_output, index=False)
    pose_df.to_csv(camera_dir / args.pose_output, index=False)
    summary = summarize_assignment(assign, cache.n_frames, len(anchors))
    (camera_dir / args.summary_output).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[two-person] {camera_dir.name}: parent and child both found in "
        f"{summary['share_with_both']:.0%} of {summary['frames']} frames "
        f"({summary['anchors_used']} labeled anchor frames used)."
    )


if __name__ == "__main__":
    main()

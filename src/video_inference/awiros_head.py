"""Awiros CrowdHuman RT-DETRv4-S joint person + head detector and window-aware filter.

Loads the Apache-2.0 Awiros CrowdHuman RT-DETRv4-S checkpoint 1:1 into native
``transformers.DFineForObjectDetection`` (no extra dependencies), enforces
window-aware person/head cardinality (``max_people=2`` outside
``extra_person_windows``, ``max_people=4`` inside) via Head-NMS + 1-to-1
Hungarian head-anchored person matching, and provides the automatic 2-Head
Close-Contact Trigger for surgical SAM 2.1 refinement.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

# Class IDs in Awiros CrowdHuman RT-DETRv4-S.
PERSON_CLASS_ID = 0
HEAD_CLASS_ID = 1

DEFAULT_INPUT_SIZE = 640
DEFAULT_HEAD_THR = 0.35
DEFAULT_EXTRA_HEAD_CONF = 0.45
DEFAULT_PERSON_THR = 0.30
DEFAULT_HEAD_NMS_IOU = 0.40
DEFAULT_HEAD_NMS_IOA = 0.60
DEFAULT_PERSON_NMS_IOU = 0.80
DEFAULT_CLUTTER_HEAD_IOA = 0.50


class FilteredDetections(NamedTuple):
    """Window-aware filtered person and head detections for one frame.

    Supports both named attribute access and 4-tuple unpacking:
    ``person_boxes, person_scores, head_boxes, head_scores = filter_window_aware(...)``.
    """

    person_boxes: np.ndarray  # (P, 4) float32 xyxy
    person_scores: np.ndarray  # (P,) float32
    head_boxes: np.ndarray  # (H, 4) float32 xyxy
    head_scores: np.ndarray  # (H,) float32


@dataclass(frozen=True)
class CloseContactWindow:
    """Contiguous frame range flagged for surgical close-contact refinement.

    Attributes:
        start_idx: Inclusive padded start index into the frame sequence.
        end_idx: Inclusive padded end index into the frame sequence.
        core_start_idx: First triggered frame index before padding.
        core_end_idx: Last triggered frame index before padding.
        start_time_s: Timestamp of ``start_idx``.
        end_time_s: Timestamp of ``end_idx``.
        seed_start_idx: Clean bookend frame near the start (best SAM seed).
        seed_end_idx: Clean bookend frame near the end (best SAM seed).
        n_trigger_frames: Number of frames inside the window that fired.
        reasons: Sorted unique trigger reasons observed in this window.
    """

    start_idx: int
    end_idx: int
    core_start_idx: int
    core_end_idx: int
    start_time_s: float
    end_time_s: float
    seed_start_idx: int
    seed_end_idx: int
    n_trigger_frames: int
    reasons: tuple[str, ...]


def iou_ioa(box_a: np.ndarray, box_b: np.ndarray) -> tuple[float, float]:
    """Return ``(iou, ioa)`` between two ``xyxy`` boxes.

    ``ioa`` is intersection over ``min(area_a, area_b)`` (containment).
    """
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(
        1e-6, (float(box_a[2]) - float(box_a[0])) * (float(box_a[3]) - float(box_a[1]))
    )
    area_b = max(
        1e-6, (float(box_b[2]) - float(box_b[0])) * (float(box_b[3]) - float(box_b[1]))
    )
    union = max(1e-6, area_a + area_b - inter)
    return inter / union, inter / min(area_a, area_b)


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thr: float,
    ioa_thr: float,
) -> list[int]:
    """Greedy NMS suppressing candidates with ``iou >= iou_thr`` or ``ioa >= ioa_thr``."""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    kept: list[int] = []
    for idx in order:
        idx_int = int(idx)
        ok = True
        for k in kept:
            iou, ioa = iou_ioa(boxes[idx_int], boxes[k])
            if iou >= iou_thr or ioa >= ioa_thr:
                ok = False
                break
        if ok:
            kept.append(idx_int)
    return kept


def max_people_for_timestamp(
    timestamp_s: float,
    extra_person_windows: Sequence[tuple[float, float]] | None = None,
    *,
    default_max: int = 2,
    extra_max: int = 4,
) -> int:
    """Return the window-aware person cap for a frame timestamp.

    Enforces ``default_max`` (2) during normal dyadic segments and ``extra_max``
    (4) inside any ``[start_s, end_s]`` extra-person window.
    """
    if extra_person_windows:
        for start_s, end_s in extra_person_windows:
            if float(start_s) <= timestamp_s <= float(end_s):
                return extra_max
    return default_max


def apply_clutter_gate_to_detections(
    raw_det: dict[str, np.ndarray],
    keep_person_mask: Sequence[bool] | np.ndarray,
    *,
    head_ioa_thr: float = DEFAULT_CLUTTER_HEAD_IOA,
) -> dict[str, np.ndarray]:
    """Drop SigLIP-rejected clutter persons and any stray heads contained in them.

    Run this **before** :func:`filter_window_aware` (or pass ``keep_person_mask``
    directly to :func:`filter_window_aware`) so high-scoring coats/curtains are
    removed prior to ``max_people`` truncation and cannot steal a slot from a
    real person or leave behind a stray head box.

    Args:
        raw_det: Dict with ``boxes`` (N, 4), ``scores`` (N,), ``labels`` (N,).
        keep_person_mask: Boolean mask aligned with the person detections in
            ``raw_det`` (``labels == PERSON_CLASS_ID``), or full-length ``(N,)``
            aligned with ``raw_det["boxes"]``. ``True`` keeps the person;
            ``False`` marks it as rejected clutter.
        head_ioa_thr: Drop any head box whose intersection-over-head-area
            (``inter / head_area``) with any rejected clutter person box is
            ``>= head_ioa_thr`` (default ``0.50``).

    Returns:
        Filtered copy of ``raw_det`` with rejected clutter person boxes and
        clutter-contained head boxes removed.
    """
    boxes = np.asarray(raw_det["boxes"], dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(raw_det["scores"], dtype=np.float32).reshape(-1)
    labels = np.asarray(raw_det["labels"], dtype=np.int64).reshape(-1)

    person_idx = np.flatnonzero(labels == PERSON_CLASS_ID)
    mask_arr = np.asarray(keep_person_mask, dtype=bool).reshape(-1)
    if len(mask_arr) == len(person_idx):
        person_keep = mask_arr
    elif len(mask_arr) == len(boxes):
        person_keep = mask_arr[person_idx]
    else:
        raise ValueError(
            f"keep_person_mask length {len(mask_arr)} does not match person "
            f"count {len(person_idx)} (or total detections {len(boxes)})."
        )

    keep_all = np.ones(len(boxes), dtype=bool)
    rejected_person_idx = person_idx[~person_keep]
    keep_all[rejected_person_idx] = False

    if len(rejected_person_idx) > 0:
        clutter_boxes = boxes[rejected_person_idx]
        thr = float(head_ioa_thr)
        for h_idx in np.flatnonzero(labels == HEAD_CLASS_ID):
            hb = boxes[h_idx]
            h_area = max(
                1e-6,
                (float(hb[2]) - float(hb[0])) * (float(hb[3]) - float(hb[1])),
            )
            for cb in clutter_boxes:
                ix1 = max(float(hb[0]), float(cb[0]))
                iy1 = max(float(hb[1]), float(cb[1]))
                ix2 = min(float(hb[2]), float(cb[2]))
                iy2 = min(float(hb[3]), float(cb[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / h_area >= thr:
                    keep_all[h_idx] = False
                    break

    return {
        "boxes": boxes[keep_all].astype(np.float32, copy=False),
        "scores": scores[keep_all].astype(np.float32, copy=False),
        "labels": labels[keep_all].astype(np.int64, copy=False),
    }


def filter_window_aware(
    raw_det: dict[str, np.ndarray],
    *,
    max_people: int = 2,
    head_thr: float = DEFAULT_HEAD_THR,
    person_thr: float = DEFAULT_PERSON_THR,
    head_nms_iou: float = DEFAULT_HEAD_NMS_IOU,
    head_nms_ioa: float = DEFAULT_HEAD_NMS_IOA,
    person_nms_iou: float = DEFAULT_PERSON_NMS_IOU,
    keep_person_mask: Sequence[bool] | np.ndarray | None = None,
    clutter_head_ioa_thr: float = DEFAULT_CLUTTER_HEAD_IOA,
    extra_head_conf: float | None = DEFAULT_EXTRA_HEAD_CONF,
) -> FilteredDetections:
    """Apply window-aware cardinality cap + head-anchored 1-to-1 person selection.

    Steps:
    0. Optional pre-truncation clutter gate (when ``keep_person_mask`` is
       provided): drops rejected clutter persons and any stray heads whose
       intersection-over-head-area with a rejected clutter box is
       ``>= clutter_head_ioa_thr``.
    1. Head NMS (``iou >= 0.40`` or ``ioa >= 0.60``) to remove nested double-head
       boxes, capped at ``max_people``. When ``max_people > 2``, rank ``>= 2``
       extra heads also require ``score >= extra_head_conf`` (default ``0.45``)
       while keeping ``head_thr`` (``0.35``) for the primary two dyad heads.
    2. Light Person NMS (``iou >= 0.80``, NO ``ioa`` containment suppression so
       a child nested inside a hugging parent box survives).
    3. 1-to-1 Hungarian head-anchored person matching eliminating CrowdHuman
       nested partial/full duplicates on the same person.
    4. Fill any remaining slot up to ``max_people`` only with non-nested
       standalone person boxes (``iou < 0.70`` vs already matched persons).

    Args:
        raw_det: Dict with ``boxes`` (N, 4), ``scores`` (N,), ``labels`` (N,).
        max_people: Maximum people/heads allowed (2 normally, 4 in extra-person
            windows).
        head_thr: Confidence threshold for head detections (class 1).
        person_thr: Confidence threshold for person detections (class 0).
        head_nms_iou: IoU threshold for head NMS.
        head_nms_ioa: IoA containment threshold for head NMS.
        person_nms_iou: IoU threshold for light exact-duplicate person NMS.
        keep_person_mask: Optional boolean mask aligned with person rows in
            ``raw_det`` (or full-length ``raw_det["boxes"]``) from SigLIP 2
            clutter gating; applied BEFORE ``max_people`` truncation.
        clutter_head_ioa_thr: Intersection-over-head-area threshold for
            dropping stray head boxes inside rejected clutter person boxes.
        extra_head_conf: Stricter confidence floor for rank ``>= 2`` heads when
            ``max_people > 2`` (default ``0.45``). Pass ``None`` to disable.

    Returns:
        :class:`FilteredDetections` ``(person_boxes, person_scores, head_boxes, head_scores)``.
    """
    if max_people <= 0:
        empty_b = np.zeros((0, 4), dtype=np.float32)
        empty_s = np.zeros((0,), dtype=np.float32)
        return FilteredDetections(empty_b, empty_s, empty_b.copy(), empty_s.copy())

    if keep_person_mask is not None:
        raw_det = apply_clutter_gate_to_detections(
            raw_det,
            keep_person_mask,
            head_ioa_thr=clutter_head_ioa_thr,
        )

    boxes = np.asarray(raw_det["boxes"], dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(raw_det["scores"], dtype=np.float32).reshape(-1)
    labels = np.asarray(raw_det["labels"], dtype=np.int64).reshape(-1)

    if len(boxes) == 0:
        empty_b = np.zeros((0, 4), dtype=np.float32)
        empty_s = np.zeros((0,), dtype=np.float32)
        return FilteredDetections(empty_b, empty_s, empty_b.copy(), empty_s.copy())

    h_mask = (labels == HEAD_CLASS_ID) & (scores >= head_thr)
    p_mask = (labels == PERSON_CLASS_ID) & (scores >= person_thr)
    hb, hs = boxes[h_mask], scores[h_mask]
    pb, ps = boxes[p_mask], scores[p_mask]

    # 1. Head NMS (kills nested double-head boxes) + window cardinality cap.
    if len(hb):
        hk = nms_boxes(hb, hs, iou_thr=head_nms_iou, ioa_thr=head_nms_ioa)[:max_people]
        if max_people > 2 and extra_head_conf is not None and len(hk) > 2:
            extra_thr = float(extra_head_conf)
            hk = [
                idx
                for rank, idx in enumerate(hk)
                if rank < 2 or float(hs[idx]) >= extra_thr
            ]
        hb, hs = hb[hk], hs[hk]

    # 2. Light Person NMS (exact duplicates only; never IoA-kill a child inside a hug).
    if len(pb):
        pk = nms_boxes(pb, ps, iou_thr=person_nms_iou, ioa_thr=1.01)
        pb, ps = pb[pk], ps[pk]

    # 3. 1-to-1 Head-Anchored Person Matching.
    if len(hb) > 0 and len(pb) > 0:
        cost = np.full((len(hb), len(pb)), 1e3, dtype=np.float64)
        for i, h_box in enumerate(hb):
            hcx = 0.5 * (float(h_box[0]) + float(h_box[2]))
            hcy = 0.5 * (float(h_box[1]) + float(h_box[3]))
            for j, p_box in enumerate(pb):
                pw = max(1.0, float(p_box[2]) - float(p_box[0]))
                ph = max(1.0, float(p_box[3]) - float(p_box[1]))
                in_x = (
                    (float(p_box[0]) - 0.15 * pw)
                    <= hcx
                    <= (float(p_box[2]) + 0.15 * pw)
                )
                in_y = (
                    (float(p_box[1]) - 0.20 * ph)
                    <= hcy
                    <= (float(p_box[1]) + 0.70 * ph)
                )
                if in_x and in_y:
                    top_dist = abs(float(h_box[1]) - float(p_box[1])) / ph
                    cost[i, j] = -float(ps[j]) + 0.35 * top_dist

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_p: list[int] = []
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 100.0:
                matched_p.append(int(c))

        # Fill any remaining slot up to max_people only if non-nested standalone person exists.
        if len(matched_p) < max_people:
            for idx in np.argsort(-ps):
                idx_int = int(idx)
                if idx_int in matched_p:
                    continue
                if all(
                    (lambda pair: pair[0] < 0.70 and pair[1] < 0.70)(
                        iou_ioa(pb[idx_int], pb[m])
                    )
                    for m in matched_p
                ):
                    matched_p.append(idx_int)
                    if len(matched_p) >= max_people:
                        break
        matched_p = sorted(matched_p, key=lambda idx: -float(ps[idx]))[:max_people]
        pb, ps = pb[matched_p], ps[matched_p]
    elif len(pb) > max_people:
        pb, ps = pb[:max_people], ps[:max_people]

    return FilteredDetections(
        person_boxes=pb.astype(np.float32, copy=False),
        person_scores=ps.astype(np.float32, copy=False),
        head_boxes=hb.astype(np.float32, copy=False),
        head_scores=hs.astype(np.float32, copy=False),
    )


def _max_pairwise_iou(boxes: np.ndarray) -> float:
    n = len(boxes)
    if n < 2:
        return 0.0
    best = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            iou, _ = iou_ioa(boxes[i], boxes[j])
            if iou > best:
                best = iou
    return best


def _heads_inside_expanded_box(
    head_boxes: np.ndarray,
    person_box: np.ndarray,
    expand: float = 1.25,
) -> int:
    """Count head box centers falling inside ``expand``-scaled ``person_box``."""
    if len(head_boxes) == 0:
        return 0
    cx = 0.5 * (float(person_box[0]) + float(person_box[2]))
    cy = 0.5 * (float(person_box[1]) + float(person_box[3]))
    hw = 0.5 * max(1.0, float(person_box[2]) - float(person_box[0])) * expand
    hh = 0.5 * max(1.0, float(person_box[3]) - float(person_box[1])) * expand
    hcx = 0.5 * (head_boxes[:, 0] + head_boxes[:, 2])
    hcy = 0.5 * (head_boxes[:, 1] + head_boxes[:, 3])
    inside = (np.abs(hcx - cx) <= hw) & (np.abs(hcy - cy) <= hh)
    return int(inside.sum())


def find_close_contact_windows(
    timestamps_s: Sequence[float],
    yolo_boxes_per_frame: Sequence[np.ndarray],
    awiros_heads_per_frame: Sequence[np.ndarray],
    *,
    box_iou_thr: float = 0.30,
    pad_s: float = 2.5,
    merge_gap_s: float = 2.0,
    min_trigger_frames: int = 1,
    box_expand: float = 1.25,
    require_heads_in_merged_box: bool = True,
    clean_iou_max: float = 0.20,
    extra_person_windows: Sequence[tuple[float, float]] | None = None,
) -> list[CloseContactWindow]:
    """Find contiguous close-contact windows using the 2-Head Close-Contact Trigger.

    A frame triggers whenever Awiros detects at least 2 heads and:
    - YOLO detects 0 people (``yolo_lost_2h``), OR
    - YOLO detects 1 person (merged dyad) with >=2 Awiros heads inside the
      ``box_expand``-scaled box (or anywhere if ``require_heads_in_merged_box=False``)
      (``yolo_merged_2h``), OR
    - YOLO detects >=2 people whose pairwise ``box_iou > box_iou_thr``
      (``high_overlap_iou``).

    Triggered runs are merged across gaps ``<= merge_gap_s``, padded by
    ``+-pad_s`` (typically 2-3 s), and matched to clean separated bookend seed
    frames (``>=2`` YOLO boxes with pairwise ``IoU <= clean_iou_max``).

    Args:
        timestamps_s: Per-frame timestamps in seconds (ascending).
        yolo_boxes_per_frame: Per-frame ``(n, 4)`` YOLO person boxes (already
            filtered to confident detections, e.g. ``>= 0.30``).
        awiros_heads_per_frame: Per-frame ``(m, 4)`` Awiros head boxes (from
            :func:`filter_window_aware`).
        box_iou_thr: Pairwise YOLO box IoU threshold above which 2 detections
            count as close contact.
        pad_s: Padding in seconds before/after each triggered run.
        merge_gap_s: Maximum time gap (seconds) between triggered frames to
            merge into one window.
        min_trigger_frames: Minimum triggered frames required to keep a window.
        box_expand: Scale factor applied to a single merged YOLO box when
            checking whether >=2 Awiros heads fall inside it.
        require_heads_in_merged_box: If True, 1-person YOLO frames trigger only
            when >=2 heads lie inside the expanded merged box.
        clean_iou_max: Maximum pairwise YOLO IoU for a bookend frame to qualify
            as a clean separated SAM 2.1 seed frame.
        extra_person_windows: Optional ``(start_s, end_s)`` intervals where an
            experimenter is present; if a triggered window overlaps one, the
            reason ``"extra_person_present"`` is recorded.

    Returns:
        List of :class:`CloseContactWindow` sorted by ``start_idx``.
    """
    n_frames = len(timestamps_s)
    if n_frames == 0:
        return []
    if len(yolo_boxes_per_frame) != n_frames or len(awiros_heads_per_frame) != n_frames:
        raise ValueError(
            "timestamps_s, yolo_boxes_per_frame, and awiros_heads_per_frame must have equal length."
        )

    times = np.asarray(timestamps_s, dtype=np.float64)
    triggers: list[tuple[int, str]] = []
    is_clean = np.zeros(n_frames, dtype=bool)

    for idx in range(n_frames):
        yboxes = np.asarray(yolo_boxes_per_frame[idx], dtype=np.float32).reshape(-1, 4)
        hboxes = np.asarray(awiros_heads_per_frame[idx], dtype=np.float32).reshape(
            -1, 4
        )
        n_yolo = len(yboxes)
        n_heads = len(hboxes)
        max_iou = _max_pairwise_iou(yboxes)

        if n_yolo >= 2 and max_iou <= clean_iou_max:
            is_clean[idx] = True

        if n_heads < 2:
            continue

        if n_yolo == 0:
            triggers.append((idx, "yolo_lost_2h"))
        elif n_yolo == 1:
            if not require_heads_in_merged_box or (
                _heads_inside_expanded_box(hboxes, yboxes[0], expand=box_expand) >= 2
            ):
                triggers.append((idx, "yolo_merged_2h"))
        elif max_iou > box_iou_thr:
            triggers.append((idx, "high_overlap_iou"))

    if not triggers:
        return []

    # Group triggered frames separated by <= merge_gap_s into runs.
    runs: list[list[tuple[int, str]]] = [[triggers[0]]]
    for item in triggers[1:]:
        prev_idx = runs[-1][-1][0]
        if times[item[0]] - times[prev_idx] <= merge_gap_s + 1e-9:
            runs[-1].append(item)
        else:
            runs.append([item])

    # Pad runs by +-pad_s and merge any overlapping padded windows.
    raw_windows: list[dict[str, Any]] = []
    for run in runs:
        if len(run) < min_trigger_frames:
            continue
        core_s = run[0][0]
        core_e = run[-1][0]
        pad_s_idx = int(np.searchsorted(times, times[core_s] - pad_s, side="left"))
        pad_e_idx = int(np.searchsorted(times, times[core_e] + pad_s, side="right")) - 1
        pad_s_idx = max(0, min(pad_s_idx, core_s))
        pad_e_idx = min(n_frames - 1, max(pad_e_idx, core_e))
        reasons = {reason for _, reason in run}
        if raw_windows and pad_s_idx <= raw_windows[-1]["end_idx"] + 1:
            prev = raw_windows[-1]
            prev["end_idx"] = max(prev["end_idx"], pad_e_idx)
            prev["core_end_idx"] = max(prev["core_end_idx"], core_e)
            prev["n_trigger"] += len(run)
            prev["reasons"].update(reasons)
        else:
            raw_windows.append(
                {
                    "start_idx": pad_s_idx,
                    "end_idx": pad_e_idx,
                    "core_start_idx": core_s,
                    "core_end_idx": core_e,
                    "n_trigger": len(run),
                    "reasons": reasons,
                }
            )

    windows: list[CloseContactWindow] = []
    for win in raw_windows:
        s_idx = int(win["start_idx"])
        e_idx = int(win["end_idx"])
        c_s = int(win["core_start_idx"])
        c_e = int(win["core_end_idx"])

        # Pick nearest clean bookend frame at/before core_start inside [s_idx, c_s].
        seed_s = s_idx
        for cand in range(c_s, s_idx - 1, -1):
            if is_clean[cand]:
                seed_s = cand
                break
        else:
            # If none inside [s_idx, c_s], scan slightly outward up to +pad_s.
            scan_lo = int(np.searchsorted(times, times[s_idx] - pad_s, side="left"))
            for cand in range(s_idx - 1, max(-1, scan_lo - 1), -1):
                if is_clean[cand]:
                    seed_s = cand
                    s_idx = cand
                    break

        # Pick nearest clean bookend frame at/after core_end inside [c_e, e_idx].
        seed_e = e_idx
        for cand in range(c_e, e_idx + 1):
            if is_clean[cand]:
                seed_e = cand
                break
        else:
            scan_hi = (
                int(np.searchsorted(times, times[e_idx] + pad_s, side="right")) - 1
            )
            for cand in range(e_idx + 1, min(n_frames, scan_hi + 1)):
                if is_clean[cand]:
                    seed_e = cand
                    e_idx = cand
                    break

        reasons_set = set(win["reasons"])
        if extra_person_windows:
            w_t0, w_t1 = float(times[s_idx]), float(times[e_idx])
            if any(
                not (w_t1 < float(es) or w_t0 > float(ee))
                for es, ee in extra_person_windows
            ):
                reasons_set.add("extra_person_present")

        windows.append(
            CloseContactWindow(
                start_idx=s_idx,
                end_idx=e_idx,
                core_start_idx=c_s,
                core_end_idx=c_e,
                start_time_s=float(times[s_idx]),
                end_time_s=float(times[e_idx]),
                seed_start_idx=seed_s,
                seed_end_idx=seed_e,
                n_trigger_frames=int(win["n_trigger"]),
                reasons=tuple(sorted(reasons_set)),
            )
        )
    return windows


# ---------------------------------------------------------------------------
# 1:1 Transformers loader & batched inference for Awiros RT-DETRv4-S
# ---------------------------------------------------------------------------


def _patch_mlp_forward_silu(mod: Any) -> None:
    """Patch HF MLPPredictionHead (hardcodes F.relu) to use F.silu on hidden layers."""
    import torch.nn.functional as nn_f

    def _fwd(x: Any) -> Any:
        for i, layer in enumerate(mod.layers):
            x = nn_f.silu(layer(x)) if i < mod.num_layers - 1 else layer(x)
        return x

    mod.forward = _fwd


def _split_in_proj(
    raw: dict[str, Any], src_prefix: str, dst_prefix: str
) -> dict[str, Any]:
    w = raw[f"{src_prefix}.in_proj_weight"]
    b = raw[f"{src_prefix}.in_proj_bias"]
    wq, wk, wv = w.chunk(3, dim=0)
    bq, bk, bv = b.chunk(3, dim=0)
    return {
        f"{dst_prefix}.q_proj.weight": wq,
        f"{dst_prefix}.q_proj.bias": bq,
        f"{dst_prefix}.k_proj.weight": wk,
        f"{dst_prefix}.k_proj.bias": bk,
        f"{dst_prefix}.v_proj.weight": wv,
        f"{dst_prefix}.v_proj.bias": bv,
        f"{dst_prefix}.o_proj.weight": raw[f"{src_prefix}.out_proj.weight"],
        f"{dst_prefix}.o_proj.bias": raw[f"{src_prefix}.out_proj.bias"],
    }


def _copy_bn(raw: dict[str, Any], src_prefix: str, dst_prefix: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for suf in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        key = f"{src_prefix}.{suf}"
        if key in raw:
            out[f"{dst_prefix}.{suf}"] = raw[key]
    return out


def _copy_conv_bn(
    raw: dict[str, Any],
    src_prefix: str,
    dst_prefix: str,
    src_conv: str = "conv",
    src_bn: str = "norm",
    dst_conv: str = "conv",
    dst_bn: str = "norm",
) -> dict[str, Any]:
    out = {f"{dst_prefix}.{dst_conv}.weight": raw[f"{src_prefix}.{src_conv}.weight"]}
    out.update(_copy_bn(raw, f"{src_prefix}.{src_bn}", f"{dst_prefix}.{dst_bn}"))
    return out


def build_awiros_state_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Remap Awiros CrowdHuman RT-DETRv4-S checkpoint keys to HF DFine keys."""
    hf_sd: dict[str, Any] = {}

    # 1. Backbone (HGNetV2)
    for key, val in raw.items():
        if not key.startswith("backbone."):
            continue
        nk = key
        if nk.startswith("backbone.stem."):
            nk = nk.replace("backbone.stem.", "model.backbone.model.embedder.", 1)
        elif nk.startswith("backbone.stages."):
            nk = nk.replace(
                "backbone.stages.", "model.backbone.model.encoder.stages.", 1
            )
        nk = nk.replace(".conv.weight", ".convolution.weight")
        nk = nk.replace(".bn.", ".normalization.")
        hf_sd[nk] = val

    # 2. Encoder input_proj
    for i in range(3):
        hf_sd[f"model.encoder_input_proj.{i}.0.weight"] = raw[
            f"encoder.input_proj.{i}.conv.weight"
        ]
        hf_sd.update(
            _copy_bn(
                raw, f"encoder.input_proj.{i}.norm", f"model.encoder_input_proj.{i}.1"
            )
        )

    # 3. Encoder AIFI
    hf_sd.update(
        _split_in_proj(
            raw,
            "encoder.encoder.0.layers.0.self_attn",
            "model.encoder.aifi.0.layers.0.self_attn",
        )
    )
    for src_name, dst_name in [
        ("norm1", "self_attn_layer_norm"),
        ("norm2", "final_layer_norm"),
        ("linear1", "mlp.layers.0"),
        ("linear2", "mlp.layers.1"),
    ]:
        hf_sd[f"model.encoder.aifi.0.layers.0.{dst_name}.weight"] = raw[
            f"encoder.encoder.0.layers.0.{src_name}.weight"
        ]
        hf_sd[f"model.encoder.aifi.0.layers.0.{dst_name}.bias"] = raw[
            f"encoder.encoder.0.layers.0.{src_name}.bias"
        ]

    # 4. Encoder lateral_convs & downsample_convs
    for i in range(2):
        hf_sd.update(
            _copy_conv_bn(
                raw, f"encoder.lateral_convs.{i}", f"model.encoder.lateral_convs.{i}"
            )
        )
        hf_sd.update(
            _copy_conv_bn(
                raw,
                f"encoder.downsample_convs.{i}.0.cv1",
                f"model.encoder.downsample_convs.{i}.conv1",
            )
        )
        hf_sd.update(
            _copy_conv_bn(
                raw,
                f"encoder.downsample_convs.{i}.0.cv2",
                f"model.encoder.downsample_convs.{i}.conv2",
            )
        )

    # 5. Encoder fpn_blocks & pan_blocks (DFineRepNCSPELAN4)
    for btype in ("fpn_blocks", "pan_blocks"):
        for i in range(2):
            sp = f"encoder.{btype}.{i}"
            dp = f"model.encoder.{btype}.{i}"
            hf_sd.update(_copy_conv_bn(raw, f"{sp}.cv1", f"{dp}.conv1"))
            hf_sd.update(_copy_conv_bn(raw, f"{sp}.cv4", f"{dp}.conv4"))
            hf_sd.update(
                _copy_conv_bn(raw, f"{sp}.cv2.0.conv1", f"{dp}.csp_rep1.conv1")
            )
            hf_sd.update(
                _copy_conv_bn(raw, f"{sp}.cv2.0.conv2", f"{dp}.csp_rep1.conv2")
            )
            hf_sd.update(
                _copy_conv_bn(
                    raw,
                    f"{sp}.cv2.0.bottlenecks.0.conv1",
                    f"{dp}.csp_rep1.bottlenecks.0.conv1",
                )
            )
            hf_sd.update(
                _copy_conv_bn(
                    raw,
                    f"{sp}.cv2.0.bottlenecks.0.conv2",
                    f"{dp}.csp_rep1.bottlenecks.0.conv2",
                )
            )
            hf_sd.update(_copy_conv_bn(raw, f"{sp}.cv2.1", f"{dp}.conv2"))
            hf_sd.update(
                _copy_conv_bn(raw, f"{sp}.cv3.0.conv1", f"{dp}.csp_rep2.conv1")
            )
            hf_sd.update(
                _copy_conv_bn(raw, f"{sp}.cv3.0.conv2", f"{dp}.csp_rep2.conv2")
            )
            hf_sd.update(
                _copy_conv_bn(
                    raw,
                    f"{sp}.cv3.0.bottlenecks.0.conv1",
                    f"{dp}.csp_rep2.bottlenecks.0.conv1",
                )
            )
            hf_sd.update(
                _copy_conv_bn(
                    raw,
                    f"{sp}.cv3.0.bottlenecks.0.conv2",
                    f"{dp}.csp_rep2.bottlenecks.0.conv2",
                )
            )
            hf_sd.update(_copy_conv_bn(raw, f"{sp}.cv3.1", f"{dp}.conv3"))

    # 6. Decoder top-level
    hf_sd["model.denoising_class_embed.weight"] = raw[
        "decoder.denoising_class_embed.weight"
    ]
    hf_sd["model.enc_output.0.weight"] = raw["decoder.enc_output.proj.weight"]
    hf_sd["model.enc_output.0.bias"] = raw["decoder.enc_output.proj.bias"]
    hf_sd["model.enc_output.1.weight"] = raw["decoder.enc_output.norm.weight"]
    hf_sd["model.enc_output.1.bias"] = raw["decoder.enc_output.norm.bias"]
    hf_sd["model.enc_score_head.weight"] = raw["decoder.enc_score_head.weight"]
    hf_sd["model.enc_score_head.bias"] = raw["decoder.enc_score_head.bias"]
    for li in range(3):
        hf_sd[f"model.enc_bbox_head.layers.{li}.weight"] = raw[
            f"decoder.enc_bbox_head.layers.{li}.weight"
        ]
        hf_sd[f"model.enc_bbox_head.layers.{li}.bias"] = raw[
            f"decoder.enc_bbox_head.layers.{li}.bias"
        ]
        hf_sd[f"model.decoder.pre_bbox_head.layers.{li}.weight"] = raw[
            f"decoder.pre_bbox_head.layers.{li}.weight"
        ]
        hf_sd[f"model.decoder.pre_bbox_head.layers.{li}.bias"] = raw[
            f"decoder.pre_bbox_head.layers.{li}.bias"
        ]
    for li in range(2):
        hf_sd[f"model.decoder.query_pos_head.layers.{li}.weight"] = raw[
            f"decoder.query_pos_head.layers.{li}.weight"
        ]
        hf_sd[f"model.decoder.query_pos_head.layers.{li}.bias"] = raw[
            f"decoder.query_pos_head.layers.{li}.bias"
        ]

    hf_sd["model.decoder.reg_scale"] = raw["decoder.decoder.reg_scale"].float()
    hf_sd["model.decoder.up"] = raw["decoder.decoder.up"].float()

    # 7. Decoder layers, LQE, class_embed, bbox_embed
    for li in range(3):
        sp = f"decoder.decoder.layers.{li}"
        dp = f"model.decoder.layers.{li}"
        hf_sd.update(_split_in_proj(raw, f"{sp}.self_attn", f"{dp}.self_attn"))
        hf_sd[f"{dp}.self_attn_layer_norm.weight"] = raw[f"{sp}.norm1.weight"]
        hf_sd[f"{dp}.self_attn_layer_norm.bias"] = raw[f"{sp}.norm1.bias"]
        hf_sd[f"{dp}.final_layer_norm.weight"] = raw[f"{sp}.norm3.weight"]
        hf_sd[f"{dp}.final_layer_norm.bias"] = raw[f"{sp}.norm3.bias"]
        hf_sd[f"{dp}.mlp.layers.0.weight"] = raw[f"{sp}.linear1.weight"]
        hf_sd[f"{dp}.mlp.layers.0.bias"] = raw[f"{sp}.linear1.bias"]
        hf_sd[f"{dp}.mlp.layers.1.weight"] = raw[f"{sp}.linear2.weight"]
        hf_sd[f"{dp}.mlp.layers.1.bias"] = raw[f"{sp}.linear2.bias"]
        hf_sd[f"{dp}.encoder_attn.num_points_scale"] = raw[
            f"{sp}.cross_attn.num_points_scale"
        ]
        hf_sd[f"{dp}.encoder_attn.sampling_offsets.weight"] = raw[
            f"{sp}.cross_attn.sampling_offsets.weight"
        ]
        hf_sd[f"{dp}.encoder_attn.sampling_offsets.bias"] = raw[
            f"{sp}.cross_attn.sampling_offsets.bias"
        ]
        hf_sd[f"{dp}.encoder_attn.attention_weights.weight"] = raw[
            f"{sp}.cross_attn.attention_weights.weight"
        ]
        hf_sd[f"{dp}.encoder_attn.attention_weights.bias"] = raw[
            f"{sp}.cross_attn.attention_weights.bias"
        ]
        hf_sd[f"{dp}.gateway.gate.weight"] = raw[f"{sp}.gateway.gate.weight"]
        hf_sd[f"{dp}.gateway.gate.bias"] = raw[f"{sp}.gateway.gate.bias"]
        hf_sd[f"{dp}.gateway.norm.weight"] = raw[f"{sp}.gateway.norm.weight"]
        hf_sd[f"{dp}.gateway.norm.bias"] = raw[f"{sp}.gateway.norm.bias"]

        for lj in range(2):
            hf_sd[f"model.decoder.lqe_layers.{li}.reg_conf.layers.{lj}.weight"] = raw[
                f"decoder.decoder.lqe_layers.{li}.reg_conf.layers.{lj}.weight"
            ]
            hf_sd[f"model.decoder.lqe_layers.{li}.reg_conf.layers.{lj}.bias"] = raw[
                f"decoder.decoder.lqe_layers.{li}.reg_conf.layers.{lj}.bias"
            ]

        for prefix in ("class_embed", "model.decoder.class_embed"):
            hf_sd[f"{prefix}.{li}.weight"] = raw[f"decoder.dec_score_head.{li}.weight"]
            hf_sd[f"{prefix}.{li}.bias"] = raw[f"decoder.dec_score_head.{li}.bias"]
        for lj in range(3):
            for prefix in ("bbox_embed", "model.decoder.bbox_embed"):
                hf_sd[f"{prefix}.{li}.layers.{lj}.weight"] = raw[
                    f"decoder.dec_bbox_head.{li}.layers.{lj}.weight"
                ]
                hf_sd[f"{prefix}.{li}.layers.{lj}.bias"] = raw[
                    f"decoder.dec_bbox_head.{li}.layers.{lj}.bias"
                ]
    return hf_sd


def resolve_awiros_weights_path(weights_path: str | Path) -> Path:
    """Resolve an Awiros RT-DETRv4-S ``.safetensors`` file from a path or directory.

    When given a directory (for example a cloned repository containing both
    ``rf-detr*`` and ``rt-detrv4s*`` checkpoints), prefers
    ``best_stg2.safetensors`` directly inside the directory, then
    ``*rt-detrv4s*/best_stg2.safetensors``, then any
    ``*rt-detrv4s*/*.safetensors``, before falling back to other
    ``.safetensors`` files.
    """
    ckpt = Path(weights_path)
    if ckpt.is_dir():
        candidate = ckpt / "best_stg2.safetensors"
        if candidate.exists():
            ckpt = candidate
        else:
            matches = (
                sorted(ckpt.rglob("*rt-detrv4s*/best_stg2.safetensors"))
                or sorted(ckpt.rglob("*rt-detrv4s*/*.safetensors"))
                or sorted(ckpt.rglob("best_stg2.safetensors"))
                or sorted(ckpt.rglob("*.safetensors"))
            )
            if not matches:
                raise FileNotFoundError(f"No .safetensors weights found under {ckpt}")
            ckpt = matches[0]
    if not ckpt.exists():
        raise FileNotFoundError(f"Awiros RT-DETRv4-S weights not found: {ckpt}")
    return ckpt


def load_awiros_rtdetrv4s(
    weights_path: str | Path,
    device: str = "cuda",
) -> Any:
    """Load Awiros CrowdHuman RT-DETRv4-S into ``transformers.DFineForObjectDetection``.

    Args:
        weights_path: Path to ``best_stg2.safetensors`` (or a directory
            containing it).
        device: Torch device string (``"cuda"``, ``"cuda:0"``, ``"cpu"``, ...).

    Returns:
        Evaluated ``DFineForObjectDetection`` model on ``device`` with SiLU
        activations patched across all decoder MLPs.
    """
    ckpt = resolve_awiros_weights_path(weights_path)

    import torch.nn as nn
    from safetensors.torch import load_file
    from transformers import DFineConfig, DFineForObjectDetection, HGNetV2Config

    raw = load_file(str(ckpt))
    hg_cfg = HGNetV2Config(
        stem_channels=[3, 16, 16],
        embedding_size=16,
        hidden_sizes=[64, 256, 512, 1024],
        stage_in_channels=[16, 64, 256, 512],
        stage_mid_channels=[16, 32, 64, 128],
        stage_out_channels=[64, 256, 512, 1024],
        stage_num_blocks=[1, 1, 2, 1],
        stage_numb_of_layers=[3, 3, 3, 3],
        stage_downsample=[False, True, True, True],
        stage_light_block=[False, False, True, True],
        stage_kernel_size=[3, 3, 5, 5],
        use_learnable_affine_block=True,
        out_indices=[2, 3, 4],
    )
    cfg = DFineConfig(
        backbone_config=hg_cfg,
        num_labels=2,
        id2label={PERSON_CLASS_ID: "person", HEAD_CLASS_ID: "head"},
        label2id={"person": PERSON_CLASS_ID, "head": HEAD_CLASS_ID},
        encoder_in_channels=[256, 512, 1024],
        encoder_hidden_dim=256,
        d_model=256,
        decoder_layers=3,
        decoder_ffn_dim=1024,
        decoder_n_points=[3, 6, 3],
        depth_mult=0.34,
        hidden_expansion=0.5,
        eval_size=None,
        anchor_image_size=[DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE],
        freeze_backbone_batch_norms=False,
        max_num_bins=32,
        reg_scale=4.0,
        up=0.5,
    )
    model = DFineForObjectDetection(cfg)
    hf_sd = build_awiros_state_dict(raw)
    missing, unexpected = model.load_state_dict(hf_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Awiros RT-DETRv4-S key mismatch: {len(missing)} missing "
            f"({missing[:5]}), {len(unexpected)} unexpected ({unexpected[:5]})."
        )

    # Upstream RT-DETRv4 uses SiLU across all decoder MLPs.
    _patch_mlp_forward_silu(model.model.enc_bbox_head)
    _patch_mlp_forward_silu(model.model.decoder.query_pos_head)
    model.model.decoder.pre_bbox_head.act = nn.SiLU()
    for head in model.bbox_embed:
        head.act = nn.SiLU()
    for lqe in model.model.decoder.lqe_layers:
        lqe.reg_conf.act = nn.SiLU()
    for layer in model.model.decoder.layers:
        layer.mlp.act = nn.SiLU()

    model.eval().to(device)
    return model


def preprocess_detr_batch(
    images: Sequence[np.ndarray],
    *,
    input_size: int = DEFAULT_INPUT_SIZE,
    input_format: str = "bgr",
    device: str = "cpu",
) -> Any:
    """Resize uint8 images to ``(input_size, input_size)`` RGB float tensor in ``[0, 1]``."""
    import cv2
    import torch

    arrs = []
    for im in images:
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if input_format == "bgr" else im
        resized = cv2.resize(
            rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR
        )
        arrs.append(resized)
    batch = np.stack(arrs, axis=0)
    use_cuda = str(device).startswith("cuda")
    cpu_tensor = torch.from_numpy(batch)
    if use_cuda:
        cpu_tensor = cpu_tensor.pin_memory()
    tensor = (
        cpu_tensor.to(
            device=device, dtype=torch.float32, non_blocking=use_cuda
        ).permute(0, 3, 1, 2)
        / 255.0
    )
    return tensor


def postprocess_detr_outputs(
    logits: Any,
    pred_boxes: Any,
    orig_sizes_hw: Sequence[tuple[int, int]],
    *,
    score_thr: float = 0.05,
    top_k: int = 300,
) -> list[dict[str, np.ndarray]]:
    """Decode RT-DETR / D-FINE sigmoid logits & normalized cxcywh boxes to pixel xyxy."""
    import torch

    # Always decode logits and boxes in FP32 even when forward ran under FP16 autocast.
    logits = logits.float()
    pred_boxes = pred_boxes.float()
    probs = logits.sigmoid()  # (B, Q, C)
    batch_n, n_queries, n_classes = probs.shape
    scores_flat, index = torch.topk(
        probs.reshape(batch_n, -1), k=min(top_k, n_queries * n_classes), dim=-1
    )
    labels = index % n_classes
    box_idx = index // n_classes
    boxes = pred_boxes.gather(dim=1, index=box_idx.unsqueeze(-1).expand(-1, -1, 4))
    cx, cy, bw, bh = boxes.unbind(-1)
    x1 = (cx - 0.5 * bw).clamp(0.0, 1.0)
    y1 = (cy - 0.5 * bh).clamp(0.0, 1.0)
    x2 = (cx + 0.5 * bw).clamp(0.0, 1.0)
    y2 = (cy + 0.5 * bh).clamp(0.0, 1.0)
    xyxy = torch.stack([x1, y1, x2, y2], dim=-1)

    out: list[dict[str, np.ndarray]] = []
    scores_np = scores_flat.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    xyxy_np = xyxy.detach().cpu().numpy()
    for i, (img_h, img_w) in enumerate(orig_sizes_hw):
        keep = scores_np[i] >= score_thr
        b = xyxy_np[i, keep].copy()
        b[:, [0, 2]] *= float(img_w)
        b[:, [1, 3]] *= float(img_h)
        out.append(
            {
                "boxes": b.astype(np.float32),
                "scores": scores_np[i, keep].astype(np.float32),
                "labels": labels_np[i, keep].astype(np.int64),
            }
        )
    return out


def detect_persons_and_heads(
    model: Any,
    images: Sequence[np.ndarray],
    *,
    input_size: int = DEFAULT_INPUT_SIZE,
    score_thr: float = 0.05,
    top_k: int = 300,
    batch_size: int = 16,
    input_format: str = "bgr",
    device: str | None = None,
    use_fp16: bool | None = None,
) -> list[dict[str, np.ndarray]]:
    """Run batched person + head inference with an Awiros RT-DETRv4-S model.

    Args:
        model: Model returned by :func:`load_awiros_rtdetrv4s` (or any callable
            accepting ``pixel_values`` and returning an object with ``.logits``
            and ``.pred_boxes``).
        images: Sequence of ``(H, W, 3)`` uint8 images (BGR by default).
        input_size: Square model input resolution (default 640).
        score_thr: Minimum sigmoid score to retain before window-aware filtering.
        top_k: Maximum top-scoring queries decoded per image.
        batch_size: Frames per forward pass.
        input_format: ``"bgr"`` (OpenCV default) or ``"rgb"``.
        device: Optional torch device override; inferred from ``model`` when omitted.
        use_fp16: Use FP16 ``torch.autocast("cuda", dtype=torch.float16)`` around
            the model forward pass on CUDA while keeping postprocessing in FP32.
            Defaults to ``True`` on CUDA devices and ``False`` otherwise.

    Returns:
        Per-image dict with keys ``boxes`` (N, 4), ``scores`` (N,), ``labels`` (N,).
    """
    import torch

    if not images:
        return []

    if device is None:
        try:
            device = str(next(model.parameters()).device)
        except (AttributeError, StopIteration):
            device = "cpu"

    on_cuda = str(device).startswith("cuda")
    use_amp = (on_cuda if use_fp16 is None else bool(use_fp16)) and on_cuda
    if on_cuda and hasattr(torch, "backends") and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = True

    results: list[dict[str, np.ndarray]] = []
    step = max(1, int(batch_size))
    for start in range(0, len(images), step):
        chunk = images[start : start + step]
        sizes = [(int(im.shape[0]), int(im.shape[1])) for im in chunk]
        pixel_values = preprocess_detr_batch(
            chunk,
            input_size=input_size,
            input_format=input_format,
            device=device,
        )
        with torch.inference_mode():
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(pixel_values=pixel_values)
            else:
                outputs = model(pixel_values=pixel_values)
        results.extend(
            postprocess_detr_outputs(
                outputs.logits,
                outputs.pred_boxes,
                sizes,
                score_thr=score_thr,
                top_k=top_k,
            )
        )
    return results

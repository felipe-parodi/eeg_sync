"""Two-person tracking, NMS, slot recycling, and runner output helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


def _bbox_area(bbox: np.ndarray) -> float:
    x1, y1, x2, y2 = bbox.astype(float)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a.astype(float)
    bx1, by1, bx2, by2 = b.astype(float)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    if inter <= 0.0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix ``(len(a), len(b))`` for xyxy box arrays."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), float)
    ix1, iy1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(
        a[:, None, 1], b[None, :, 1]
    )
    ix2, iy2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(
        a[:, None, 3], b[None, :, 3]
    )
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def greedy_nms(
    indices: np.ndarray, boxes: np.ndarray, scores: np.ndarray, iou_thresh: float
) -> np.ndarray:
    """Greedy NMS on pre-sorted detection indices."""
    del scores
    idx = np.asarray(indices, int)
    if idx.size <= 1:
        return idx
    ious = box_iou_matrix(boxes[idx], boxes[idx])
    keep, suppressed = [], np.zeros(len(idx), bool)
    for pos in range(len(idx)):
        if not suppressed[pos]:
            keep.append(int(idx[pos]))
            suppressed |= ious[pos] > iou_thresh
            suppressed[pos] = True
    return np.asarray(keep, int)


@dataclass
class AssignedDetection:
    track_id: int
    track_label: str
    bbox: np.ndarray
    confidence: float
    detection_index: int


@dataclass
class TwoPersonTrackerState:
    parent_bbox: Optional[np.ndarray] = None
    child_bbox: Optional[np.ndarray] = None


def assign_two_person_tracks(
    detections: List[Dict],
    state: Optional[TwoPersonTrackerState] = None,
    min_iou_for_temporal: float = 0.05,
) -> Tuple[List[AssignedDetection], TwoPersonTrackerState]:
    """Assign stable parent/child identities to exactly two detections."""
    if len(detections) != 2:
        raise ValueError(f"Expected exactly 2 detections, got {len(detections)}")
    state = state or TwoPersonTrackerState()
    boxes = [np.asarray(d.get("bbox"), float) for d in detections]
    if any(b.shape != (4,) for b in boxes):
        raise ValueError("Each detection bbox must be a 4-element xyxy array")
    area_p = 0 if _bbox_area(boxes[0]) >= _bbox_area(boxes[1]) else 1
    if state.parent_bbox is None or state.child_bbox is None:
        p_idx = area_p
    else:
        same = bbox_iou(boxes[0], state.parent_bbox) + bbox_iou(
            boxes[1], state.child_bbox
        )
        swap = bbox_iou(boxes[1], state.parent_bbox) + bbox_iou(
            boxes[0], state.child_bbox
        )
        p_idx = (
            area_p
            if max(same, swap) < min_iou_for_temporal
            else (0 if same >= swap else 1)
        )
    assigned = [
        AssignedDetection(
            tid, lbl, boxes[i], float(detections[i].get("confidence", 1.0)), i
        )
        for tid, lbl, i in ((0, "parent", p_idx), (1, "child", 1 - p_idx))
    ]
    return assigned, TwoPersonTrackerState(
        assigned[0].bbox.copy(), assigned[1].bbox.copy()
    )


def assign_single_person_track(
    det: Dict[str, Any], state: Optional[TwoPersonTrackerState]
) -> Tuple[AssignedDetection, TwoPersonTrackerState]:
    """Match a single detection to parent (0) or child (1) by IoU against ``state``."""
    bbox, st = np.asarray(det["bbox"], float), state or TwoPersonTrackerState()
    p_iou = bbox_iou(bbox, st.parent_bbox) if st.parent_bbox is not None else -1.0
    c_iou = bbox_iou(bbox, st.child_bbox) if st.child_bbox is not None else -1.0
    is_child = c_iou > p_iou and c_iou > 0.0
    tid, lbl = (1, "child") if is_child else (0, "parent")
    new_st = TwoPersonTrackerState(
        parent_bbox=(
            st.parent_bbox.copy()
            if is_child and st.parent_bbox is not None
            else (None if is_child else bbox.copy())
        ),
        child_bbox=(
            bbox.copy()
            if is_child
            else (st.child_bbox.copy() if st.child_bbox is not None else None)
        ),
    )
    return (
        AssignedDetection(tid, lbl, bbox, float(det.get("confidence", 1.0)), 0),
        new_st,
    )


def track_label_for_id(track_id: int, max_persons: int, tracker_backend: str) -> str:
    if max_persons == 2 and tracker_backend == "internal":
        return "parent" if track_id == 0 else "child"
    return f"person_{track_id:02d}"


def assign_output_track_slot(
    source_track_id: int,
    frame_idx: int,
    max_persons: int,
    source_to_output: Dict[int, int],
    output_to_source: Dict[int, int],
    last_seen_by_output: Dict[int, int],
    active_output_slots: Set[int],
) -> int:
    """Map an external tracker ID into ``0..max_persons-1``, recycling oldest inactive slot."""
    slot = source_to_output.get(source_track_id)
    if slot is None:
        free = next((s for s in range(max_persons) if s not in output_to_source), None)
        if free is not None:
            slot = free
        else:
            pool = [
                s for s in range(max_persons) if s not in active_output_slots
            ] or list(range(max_persons))
            slot = min(pool, key=lambda s: last_seen_by_output.get(s, -1))
            if (old := output_to_source.get(slot)) is not None:
                source_to_output.pop(old, None)
        source_to_output[source_track_id] = slot
        output_to_source[slot] = source_track_id
    last_seen_by_output[slot] = frame_idx
    active_output_slots.add(slot)
    return slot


@dataclass
class FrameTrackerState:
    two_person: Optional[TwoPersonTrackerState] = None
    source_to_output: Dict[int, int] = field(default_factory=dict)
    output_to_source: Dict[int, int] = field(default_factory=dict)
    last_seen_by_output: Dict[int, int] = field(default_factory=dict)


def _person_rec(
    tid: int, label: str, det: Dict[str, Any], src_tid: Optional[int] = None
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "track_id": tid,
        "track_label": label,
        "bbox_xyxy": np.asarray(det["bbox"], float).tolist(),
        "confidence": float(det.get("confidence", 1.0)),
        "keypoints_3d": np.asarray(det["pred_keypoints_3d"], float).tolist(),
    }
    if src_tid is not None:
        rec["source_tracker_id"] = src_tid
    return rec


def assign_frame_persons(
    detections: List[Dict[str, Any]],
    *,
    frame_idx: int,
    max_persons: int,
    tracker_backend: str,
    tracker_adapter: Any,
    state: FrameTrackerState,
    image: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Assign track IDs/labels to per-frame detections using external or internal tracking."""
    persons: List[Dict[str, Any]] = []
    if tracker_adapter is not None:
        xyxy = (
            np.asarray([d["bbox"] for d in detections], float)
            if detections
            else np.zeros((0, 4))
        )
        confs = (
            np.asarray([float(d["confidence"]) for d in detections], float)
            if detections
            else np.zeros(0)
        )
        tids = tracker_adapter.assign(xyxy, confs, image)
        if tids and detections:
            active = {
                state.source_to_output[int(t)]
                for t in tids
                if t is not None and int(t) in state.source_to_output
            }
            for di, src in enumerate(tids[: len(detections)]):
                if src is None:
                    continue
                out_tid = assign_output_track_slot(
                    int(src),
                    frame_idx,
                    max_persons,
                    state.source_to_output,
                    state.output_to_source,
                    state.last_seen_by_output,
                    active,
                )
                persons.append(
                    _person_rec(
                        out_tid,
                        track_label_for_id(out_tid, max_persons, tracker_backend),
                        detections[di],
                        int(src),
                    )
                )
    elif len(detections) >= 2 and max_persons == 2:
        top2 = sorted(
            detections,
            key=lambda d: _bbox_area(np.asarray(d["bbox"], float)),
            reverse=True,
        )[:2]
        assigned, state.two_person = assign_two_person_tracks(
            top2, state=state.two_person
        )
        persons = [
            _person_rec(a.track_id, a.track_label, top2[a.detection_index])
            for a in assigned
        ]
    elif len(detections) == 1 and max_persons == 2 and tracker_backend == "internal":
        a, state.two_person = assign_single_person_track(
            detections[0], state.two_person
        )
        persons = [_person_rec(a.track_id, a.track_label, detections[0])]
    else:
        persons = [
            _person_rec(i, track_label_for_id(i, max_persons, tracker_backend), d)
            for i, d in enumerate(detections[:max_persons])
        ]
    return sorted(persons, key=lambda p: int(p["track_id"]))


def finalize_frame_output(
    frame_outputs: List[Dict[str, Any]],
    frame_idx: int,
    image_name: str,
    persons: List[Dict[str, Any]],
    *,
    max_persons: int,
    enforce_exact_person_count: bool,
    keep_empty_frames: bool,
) -> None:
    if enforce_exact_person_count and len(persons) != max_persons:
        persons = []
    if persons or keep_empty_frames:
        frame_outputs.append(
            {
                "frame_idx": frame_idx,
                "image_name": image_name,
                "persons": persons,
                "num_persons_detected": len(persons),
            }
        )


def write_runner_payload(
    output_json: str | Path, payload: Dict[str, Any]
) -> Dict[str, Any]:
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload

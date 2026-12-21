"""Automated Phase-1 3-person experimenter intrusion pre-scan.

Pure-NumPy/Python window-grouping and clutter-filtering core plus a lazy-loaded
GPU runner using Awiros CrowdHuman RT-DETRv4-S and SigLIP 2 NaFlex.

Flags sustained (>= 2.0 s contiguous or >= 3 sampled hits within 10 s)
third-person appearances outside ``extra_person_windows`` so the portal can
show a friendly, non-blocking heads-up banner on the anchor-labeling page.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from video_inference.awiros_head import iou_ioa
from video_inference.siglip2_reid import is_clutter_score

DEFAULT_P_BANK_THR = 0.40
DEFAULT_MIN_MARGIN: float | None = None
DEFAULT_PERSON_SCORE_THR = 0.30
DEFAULT_DYAD_DEDUP_IOU = 0.70
DEFAULT_DYAD_MAX_IOA = 0.40
DEFAULT_STATIONARY_STD_FRAC = 0.025
DEFAULT_MIN_DURATION_S = 2.0
DEFAULT_MIN_HITS = 3
DEFAULT_MAX_GAP_S = 10.0
DEFAULT_SAMPLE_STEP_S = 2.0
DEFAULT_CLUSTER_LINK_DIAG_FRAC = 0.20
DEFAULT_SIGLIP_BATCH_SIZE = 32

_MERGE_THREAD_LOCK = threading.Lock()


@dataclass(frozen=True)
class FrameIntrusionInput:
    """Per-frame detections and optional SigLIP 2 clutter scores for pre-scan.

    Attributes:
        timestamp_s: Frame timestamp in seconds on this camera's clock.
        person_boxes: ``(N, 4)`` float ``xyxy`` person boxes in pixels.
        person_scores: ``(N,)`` float person detection confidence scores.
        head_boxes: Optional ``(H, 4)`` float ``xyxy`` head boxes in pixels.
        head_scores: Optional ``(H,)`` float head detection confidence scores.
        p_bank: Optional ``(N,)`` SigLIP 2 ``p_person_bank`` probabilities
            aligned with ``person_boxes``.
        margin: Optional ``(N,)`` SigLIP 2 ``max(pos) - max(neg)`` logit
            margins aligned with ``person_boxes``.
        frame_idx: Optional source frame index.
    """

    timestamp_s: float
    person_boxes: np.ndarray
    person_scores: np.ndarray
    head_boxes: np.ndarray | None = None
    head_scores: np.ndarray | None = None
    p_bank: np.ndarray | None = None
    margin: np.ndarray | None = None
    frame_idx: int | None = None


def format_mmss(seconds: float) -> str:
    """Format non-negative seconds as ``MM:SS`` (zero-padded minutes and seconds)."""
    total = max(0, int(round(float(seconds))))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _coerce_frame_input(
    item: FrameIntrusionInput | Mapping[str, Any],
) -> FrameIntrusionInput:
    """Normalize a dict or :class:`FrameIntrusionInput` into a typed dataclass."""
    if isinstance(item, FrameIntrusionInput):
        return item
    person_boxes = np.asarray(item.get("person_boxes", ()), dtype=np.float32).reshape(
        -1, 4
    )
    person_scores = np.asarray(item.get("person_scores", ()), dtype=np.float32).reshape(
        -1
    )
    head_raw = item.get("head_boxes")
    head_boxes = (
        None
        if head_raw is None
        else np.asarray(head_raw, dtype=np.float32).reshape(-1, 4)
    )
    head_scores_raw = item.get("head_scores")
    head_scores = (
        None
        if head_scores_raw is None
        else np.asarray(head_scores_raw, dtype=np.float32).reshape(-1)
    )
    p_bank_raw = item.get("p_bank")
    p_bank = (
        None
        if p_bank_raw is None
        else np.asarray(p_bank_raw, dtype=np.float32).reshape(-1)
    )
    margin_raw = item.get("margin")
    margin = (
        None
        if margin_raw is None
        else np.asarray(margin_raw, dtype=np.float32).reshape(-1)
    )
    frame_idx_raw = item.get("frame_idx")
    return FrameIntrusionInput(
        timestamp_s=float(item["timestamp_s"]),
        person_boxes=person_boxes,
        person_scores=person_scores,
        head_boxes=head_boxes,
        head_scores=head_scores,
        p_bank=p_bank,
        margin=margin,
        frame_idx=None if frame_idx_raw is None else int(frame_idx_raw),
    )


def _is_excluded_timestamp(
    timestamp_s: float,
    extra_person_windows: Sequence[tuple[float, float]],
) -> bool:
    """Return True if ``timestamp_s`` lies inside any ``extra_person_windows`` span."""
    for start_s, end_s in extra_person_windows:
        if float(start_s) <= timestamp_s <= float(end_s):
            return True
    return False


def _extract_extra_person_boxes(
    frame: FrameIntrusionInput,
    *,
    p_bank_thr: float,
    min_margin: float | None,
    person_score_thr: float,
    dyad_dedup_iou: float,
    dyad_max_ioa: float,
) -> tuple[list[np.ndarray], int]:
    """Filter one frame's person detections and return ``(extra_boxes, n_people)``.

    Applies:
    1. Person confidence filter + SigLIP 2 clutter gate (``p_bank >= p_bank_thr``
       and optional ``margin >= min_margin``).
    2. Primary dyad selection (top-2 non-duplicate person boxes, deduplicating
       near-identical boxes with ``iou >= dyad_dedup_iou``).
    3. Spatial dyad separation (3rd+ candidates require ``ioa < dyad_max_ioa``
       against every already-accepted person box so duplicate torso/partial
       boxes on the same person never trigger false 3-person alarms).
    """
    boxes = np.asarray(frame.person_boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(frame.person_scores, dtype=np.float32).reshape(-1)
    if len(boxes) == 0 or len(scores) == 0:
        return [], 0
    if len(boxes) != len(scores):
        raise ValueError(
            f"person_boxes length {len(boxes)} != person_scores length {len(scores)}."
        )

    keep = scores >= float(person_score_thr)
    if frame.p_bank is not None:
        p_bank = np.asarray(frame.p_bank, dtype=np.float32).reshape(-1)
        if len(p_bank) != len(boxes):
            raise ValueError(
                f"p_bank length {len(p_bank)} != person_boxes length {len(boxes)}."
            )
        margin_arr: np.ndarray | None = None
        if frame.margin is not None:
            margin_arr = np.asarray(frame.margin, dtype=np.float32).reshape(-1)
            if len(margin_arr) != len(boxes):
                raise ValueError(
                    f"margin length {len(margin_arr)} != person_boxes length {len(boxes)}."
                )
        clutter = np.asarray(
            is_clutter_score(
                p_bank,
                margin_arr,
                clutter_bank_thr=float(p_bank_thr),
                min_margin=min_margin,
            ),
            dtype=bool,
        )
        keep = keep & ~clutter

    valid_idx = np.flatnonzero(keep)
    if len(valid_idx) < 3:
        return [], int(len(valid_idx))

    # Sort descending by confidence score (tie-break by area descending).
    areas = np.maximum(0.0, boxes[valid_idx, 2] - boxes[valid_idx, 0]) * np.maximum(
        0.0, boxes[valid_idx, 3] - boxes[valid_idx, 1]
    )
    order = np.lexsort((-areas, -scores[valid_idx]))
    ordered = valid_idx[order]

    dyad: list[np.ndarray] = []
    extras: list[np.ndarray] = []
    for idx in ordered:
        cand = boxes[int(idx)]
        if len(dyad) < 2:
            is_dup = False
            for existing in dyad:
                iou, _ = iou_ioa(cand, existing)
                if iou >= float(dyad_dedup_iou):
                    is_dup = True
                    break
            if not is_dup:
                dyad.append(cand)
            continue

        # 3rd+ candidate: must be spatially separated from both dyad boxes
        # and any previously accepted extra-person boxes.
        separated = True
        for existing in (*dyad, *extras):
            _, ioa = iou_ioa(cand, existing)
            if ioa >= float(dyad_max_ioa):
                separated = False
                break
        if separated:
            extras.append(cand)

    return extras, len(dyad) + len(extras)


@dataclass
class _ExtraCluster:
    """Spatiotemporal cluster of candidate 3rd-person boxes."""

    sample_indices: list[int]
    timestamps: list[float]
    boxes: list[np.ndarray]
    peak_people: int


def _box_center(box: np.ndarray) -> tuple[float, float]:
    return (
        0.5 * (float(box[0]) + float(box[2])),
        0.5 * (float(box[1]) + float(box[3])),
    )


def _passes_temporal_persistence(
    timestamps: Sequence[float],
    sample_indices: Sequence[int],
    *,
    min_duration_s: float,
    min_hits: int,
    max_gap_s: float,
) -> bool:
    """Return True if hits span >= ``min_duration_s`` contiguously or >= ``min_hits`` within ``max_gap_s``."""
    n = len(timestamps)
    if n < 2:
        return False

    # Condition A: >= min_duration_s contiguous run of sampled frames
    # (consecutive sampled indices with no clean frame in between).
    run_start_t = float(timestamps[0])
    prev_idx = int(sample_indices[0])
    for t, sidx in zip(timestamps[1:], sample_indices[1:]):
        if int(sidx) - prev_idx == 1:
            if float(t) - run_start_t >= float(min_duration_s) - 1e-9:
                return True
        else:
            run_start_t = float(t)
        prev_idx = int(sidx)

    # Condition B: >= min_hits sampled hits within any max_gap_s window.
    if n >= int(min_hits):
        left = 0
        for right in range(n):
            while (
                float(timestamps[right]) - float(timestamps[left])
                > float(max_gap_s) + 1e-9
            ):
                left += 1
            if (right - left + 1) >= int(min_hits):
                return True

    return False


def detect_intrusion_windows_from_frame_detections(
    frame_detections: Sequence[FrameIntrusionInput | Mapping[str, Any]],
    *,
    camera_id: str = "camera_a",
    image_size: tuple[int, int] = (854, 480),
    extra_person_windows: Sequence[tuple[float, float]] = (),
    p_bank_thr: float = DEFAULT_P_BANK_THR,
    min_margin: float | None = DEFAULT_MIN_MARGIN,
    person_score_thr: float = DEFAULT_PERSON_SCORE_THR,
    dyad_dedup_iou: float = DEFAULT_DYAD_DEDUP_IOU,
    dyad_max_ioa: float = DEFAULT_DYAD_MAX_IOA,
    stationary_std_frac: float = DEFAULT_STATIONARY_STD_FRAC,
    min_duration_s: float = DEFAULT_MIN_DURATION_S,
    min_hits: int = DEFAULT_MIN_HITS,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
) -> list[dict[str, Any]]:
    """Detect sustained unexcluded 3+ person windows from per-frame detections.

    Applies all five gates in order:
    1. SigLIP 2 clutter gate (``p_bank >= p_bank_thr`` + optional ``min_margin``).
    2. Spatial dyad separation (``ioa < dyad_max_ioa`` against top-2 person boxes).
    3. Stationary-clutter filter (drops extra-person tracks whose 2D center std
       across the run is ``< stationary_std_frac * frame_diag``).
    4. Temporal persistence (``>= min_duration_s`` contiguous or ``>= min_hits``
       sampled hits within ``max_gap_s``).
    5. Exclusion filtering (skips frames already inside ``extra_person_windows``).

    Args:
        frame_detections: Sequence of :class:`FrameIntrusionInput` or matching dicts.
        camera_id: Camera identifier written into each output entry.
        image_size: ``(width, height)`` in pixels used for frame diagonal scaling.
        extra_person_windows: Existing ``(start_s, end_s)`` exclusion spans on this
            camera's clock.
        p_bank_thr: Minimum SigLIP 2 ``p_person_bank`` score to treat a crop as a
            real person (default ``0.40``).
        min_margin: Optional minimum SigLIP 2 ``pos - neg`` logit margin.
        person_score_thr: Minimum detector person score (default ``0.30``).
        dyad_dedup_iou: IoU threshold for suppressing duplicate primary dyad boxes.
        dyad_max_ioa: Maximum allowed IoA between a 3rd+ candidate and any
            already-accepted person box (default ``0.40``).
        stationary_std_frac: Minimum 2D center std as a fraction of frame diagonal
            to accept a candidate as a moving person rather than stationary clutter
            (default ``0.025``).
        min_duration_s: Minimum contiguous span in seconds (default ``2.0``).
        min_hits: Minimum sampled hits within ``max_gap_s`` (default ``3``).
        max_gap_s: Maximum temporal gap in seconds to group hits into one run
            (default ``10.0``).

    Returns:
        List of dicts ``{camera_id, start_s, end_s, start_mmss, end_mmss,
        peak_people, n_hits}`` sorted by ``start_s``.
    """
    if not frame_detections:
        return []

    frames = sorted(
        (_coerce_frame_input(item) for item in frame_detections),
        key=lambda f: f.timestamp_s,
    )
    diag = max(1.0, math.hypot(float(image_size[0]), float(image_size[1])))
    link_dist_px = DEFAULT_CLUSTER_LINK_DIAG_FRAC * diag
    stationary_min_std_px = float(stationary_std_frac) * diag

    active_clusters: list[_ExtraCluster] = []
    finished_clusters: list[_ExtraCluster] = []

    for sample_idx, frame in enumerate(frames):
        ts = float(frame.timestamp_s)

        # Stage 5: skip timestamps already covered by extra_person_windows.
        if _is_excluded_timestamp(ts, extra_person_windows):
            # Retire any active clusters that have now gone stale.
            still_active: list[_ExtraCluster] = []
            for cl in active_clusters:
                if ts - cl.timestamps[-1] > float(max_gap_s):
                    finished_clusters.append(cl)
                else:
                    still_active.append(cl)
            active_clusters = still_active
            continue

        # Close stale clusters before matching this frame.
        still_active = []
        for cl in active_clusters:
            if ts - cl.timestamps[-1] > float(max_gap_s):
                finished_clusters.append(cl)
            else:
                still_active.append(cl)
        active_clusters = still_active

        # Stages 1 & 2: clutter gate + spatial dyad separation.
        extra_boxes, n_people = _extract_extra_person_boxes(
            frame,
            p_bank_thr=p_bank_thr,
            min_margin=min_margin,
            person_score_thr=person_score_thr,
            dyad_dedup_iou=dyad_dedup_iou,
            dyad_max_ioa=dyad_max_ioa,
        )
        if not extra_boxes:
            continue

        # Match extra boxes to open spatiotemporal clusters by globally
        # smallest center distance so a stationary coat always binds to its
        # own cluster (dist ~0) and never gets stolen by a newly entering person.
        candidate_pairs: list[tuple[float, int, int]] = []
        for bi, box in enumerate(extra_boxes):
            bcx, bcy = _box_center(box)
            for ci, cl in enumerate(active_clusters):
                lcx, lcy = _box_center(cl.boxes[-1])
                dist = math.hypot(bcx - lcx, bcy - lcy)
                iou_val, _ = iou_ioa(box, cl.boxes[-1])
                if dist <= link_dist_px or iou_val >= 0.10:
                    candidate_pairs.append((dist, bi, ci))
        candidate_pairs.sort(key=lambda item: item[0])

        matched_boxes: set[int] = set()
        matched_clusters: set[int] = set()
        for _dist, bi, ci in candidate_pairs:
            if bi in matched_boxes or ci in matched_clusters:
                continue
            cl = active_clusters[ci]
            cl.sample_indices.append(sample_idx)
            cl.timestamps.append(ts)
            cl.boxes.append(extra_boxes[bi])
            cl.peak_people = max(cl.peak_people, n_people)
            matched_boxes.add(bi)
            matched_clusters.add(ci)

        for bi, box in enumerate(extra_boxes):
            if bi in matched_boxes:
                continue
            active_clusters.append(
                _ExtraCluster(
                    sample_indices=[sample_idx],
                    timestamps=[ts],
                    boxes=[box],
                    peak_people=n_people,
                )
            )

    all_clusters = finished_clusters + active_clusters

    # Stages 3 & 4: stationary-clutter filter + temporal persistence.
    surviving: list[_ExtraCluster] = []
    for cl in all_clusters:
        if not _passes_temporal_persistence(
            cl.timestamps,
            cl.sample_indices,
            min_duration_s=min_duration_s,
            min_hits=min_hits,
            max_gap_s=max_gap_s,
        ):
            continue
        centers = np.array([_box_center(b) for b in cl.boxes], dtype=np.float64)
        spread = float(
            math.hypot(float(np.std(centers[:, 0])), float(np.std(centers[:, 1])))
        )
        if spread < stationary_min_std_px:
            continue
        surviving.append(cl)

    if not surviving:
        return []

    # Merge overlapping or nearby (<= max_gap_s) surviving clusters into clean
    # reported windows (preserving per-window unique hit timestamps).
    surviving.sort(key=lambda cl: cl.timestamps[0])
    merged: list[tuple[float, float, int, set[float]]] = []
    for cl in surviving:
        c_start = float(cl.timestamps[0])
        c_end = float(cl.timestamps[-1])
        c_ts = set(float(t) for t in cl.timestamps)
        if merged and c_start <= merged[-1][1] + float(max_gap_s):
            prev_start, prev_end, prev_peak, prev_ts = merged[-1]
            merged[-1] = (
                min(prev_start, c_start),
                max(prev_end, c_end),
                max(prev_peak, cl.peak_people),
                prev_ts | c_ts,
            )
        else:
            merged.append((c_start, c_end, cl.peak_people, c_ts))

    results: list[dict[str, Any]] = []
    for start_s, end_s, peak_people, hit_ts in merged:
        results.append(
            {
                "camera_id": str(camera_id),
                "start_s": round(float(start_s), 2),
                "end_s": round(float(end_s), 2),
                "start_mmss": format_mmss(start_s),
                "end_mmss": format_mmss(end_s),
                "peak_people": int(peak_people),
                "n_hits": int(len(hit_ts)),
            }
        )
    return results


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically so concurrent camera pre-scans do not corrupt it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


@contextmanager
def _exclusive_file_lock(
    lock_path: Path, *, timeout_s: float = 15.0, stale_s: float = 60.0
) -> Iterator[None]:
    """Cross-process exclusive lock file using atomic ``O_CREAT | O_EXCL``."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    fd: int | None = None
    attempt = 0
    while True:
        try:
            fd = os.open(
                str(lock_path),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
            try:
                os.write(fd, f"{os.getpid()}:{threading.get_ident()}\n".encode())
            except OSError:
                pass
            break
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
                if age > float(stale_s):
                    lock_path.unlink()
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for intrusion prescan lock: {lock_path}"
                )
            attempt += 1
            time.sleep(min(0.05, 0.005 * attempt))
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            lock_path.unlink()
        except OSError:
            pass


def camera_intrusion_output_path(output_dir: Path, camera_id: str) -> Path:
    """Return a race-free per-camera output path for parallel intrusion pre-scans."""
    safe_cam = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(camera_id)).strip("_") or "camera"
    return Path(output_dir) / f"suspected_intrusions_{safe_cam}.json"


def merge_suspected_intrusion_files(
    input_paths: Sequence[Path], output_path: Path
) -> list[dict[str, Any]]:
    """Atomically merge per-camera intrusion JSON files into one combined file.

    Missing or malformed inputs are skipped cleanly so partial camera runs still
    produce a valid, deterministically sorted output JSON.
    """
    combined: list[dict[str, Any]] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, list):
            continue
        for entry in payload:
            if isinstance(entry, dict):
                combined.append(dict(entry))
    combined.sort(
        key=lambda item: (
            str(item.get("camera_id", "")),
            float(item.get("start_s", 0.0)),
            float(item.get("end_s", 0.0)),
        )
    )
    _atomic_write_json(Path(output_path), combined)
    return combined


def score_candidate_frames_batched(
    siglip_backend: Any,
    images: Sequence[np.ndarray],
    boxes_per_frame: Sequence[np.ndarray],
    candidate_indices: Sequence[int],
    *,
    pad_frac: float = 0.10,
    batch_size: int = DEFAULT_SIGLIP_BATCH_SIZE,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray | None]]:
    """Score all candidate frames in one batched SigLIP 2 call and slice back per frame.

    Passing all candidate frames together lets ``SigLIP2Backend.score_crops`` fill
    full GPU batches (default ``batch_size=32``) instead of invoking one forward
    pass per candidate frame.
    """
    if not candidate_indices:
        return {}, {}
    cand_imgs: list[np.ndarray] = []
    cand_boxes: list[np.ndarray] = []
    counts: list[int] = []
    for idx in candidate_indices:
        boxes = np.asarray(boxes_per_frame[idx], dtype=np.float32)
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            boxes = boxes.reshape(-1, 4) if boxes.size else np.zeros((0, 4), np.float32)
        cand_imgs.append(images[idx])
        cand_boxes.append(boxes)
        counts.append(int(len(boxes)))

    scored = siglip_backend.score_crops(
        cand_imgs,
        cand_boxes,
        pad_frac=pad_frac,
        batch_size=max(1, int(batch_size)),
    )
    p_all = np.asarray(scored.p_person_bank, dtype=np.float32)
    margin_raw = getattr(scored, "pos_minus_neg_margin", None)
    margin_all = (
        np.asarray(margin_raw, dtype=np.float32) if margin_raw is not None else None
    )

    p_bank_by_frame: dict[int, np.ndarray] = {}
    margin_by_frame: dict[int, np.ndarray | None] = {}
    cursor = 0
    for idx, n_box in zip(candidate_indices, counts):
        nxt = cursor + n_box
        p_bank_by_frame[int(idx)] = p_all[cursor:nxt]
        margin_by_frame[int(idx)] = (
            margin_all[cursor:nxt] if margin_all is not None else None
        )
        cursor = nxt
    return p_bank_by_frame, margin_by_frame


def write_suspected_intrusions(
    output_path: Path,
    windows: Sequence[dict[str, Any]],
    *,
    camera_id: str | None = None,
    merge_existing: bool = False,
) -> list[dict[str, Any]]:
    """Write ``suspected_intrusions.json`` (optionally merging across cameras)."""
    output_path = Path(output_path)

    def _do_write() -> list[dict[str, Any]]:
        combined: list[dict[str, Any]] = []
        if merge_existing and output_path.exists():
            try:
                existing = json.loads(output_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                existing = []
            if isinstance(existing, list):
                for entry in existing:
                    if not isinstance(entry, dict):
                        continue
                    if camera_id is not None and entry.get("camera_id") == camera_id:
                        continue
                    combined.append(entry)
        combined.extend(dict(w) for w in windows)
        combined.sort(
            key=lambda item: (
                str(item.get("camera_id", "")),
                float(item.get("start_s", 0.0)),
                float(item.get("end_s", 0.0)),
            )
        )
        _atomic_write_json(output_path, combined)
        return combined

    if not merge_existing:
        return _do_write()
    lock_path = output_path.parent / f".{output_path.name}.lock"
    with _MERGE_THREAD_LOCK:
        with _exclusive_file_lock(lock_path):
            return _do_write()


def _subsample_frame_rows(
    frame_rows: Sequence[tuple[int, float, str]],
    *,
    sample_step_s: float = DEFAULT_SAMPLE_STEP_S,
) -> list[tuple[int, float, str]]:
    """Keep one frame roughly every ``sample_step_s`` seconds."""
    if not frame_rows:
        return []
    step = max(0.0, float(sample_step_s))
    if step <= 0.0:
        return list(frame_rows)
    selected: list[tuple[int, float, str]] = []
    last_t = -float("inf")
    for row in frame_rows:
        ts = float(row[1])
        if ts - last_t >= step - 1e-6:
            selected.append(row)
            last_t = ts
    return selected


def run_intrusion_prescan(
    camera_dir: Path,
    *,
    awiros_model: str | Path,
    siglip2_model: str | Path,
    camera_id: str | None = None,
    session_config_path: Path | None = None,
    output_path: Path | None = None,
    sample_step_s: float = DEFAULT_SAMPLE_STEP_S,
    device: str = "auto",
    p_bank_thr: float = DEFAULT_P_BANK_THR,
    min_margin: float | None = DEFAULT_MIN_MARGIN,
    person_score_thr: float = DEFAULT_PERSON_SCORE_THR,
    dyad_max_ioa: float = DEFAULT_DYAD_MAX_IOA,
    stationary_std_frac: float = DEFAULT_STATIONARY_STD_FRAC,
    batch_size: int = 16,
    siglip_batch_size: int = DEFAULT_SIGLIP_BATCH_SIZE,
    merge_into_output: bool = False,
) -> list[dict[str, Any]]:
    """Run the Phase-1 GPU intrusion pre-scan on one camera's extracted frames.

    Samples frames every ``sample_step_s`` seconds (default 2.0 s), runs
    Awiros RT-DETRv4-S person+head detection, runs SigLIP 2 NaFlex clutter
    scoring only on frames with ``>= 3`` candidate people, filters via
    :func:`detect_intrusion_windows_from_frame_detections`, and writes
    ``suspected_intrusions.json``.
    """
    import cv2
    import pandas as pd

    from video_inference.awiros_head import (
        HEAD_CLASS_ID,
        PERSON_CLASS_ID,
        detect_persons_and_heads,
        load_awiros_rtdetrv4s,
    )
    from video_inference.device import resolve_device
    from video_inference.siglip2_reid import SigLIP2Backend

    cam_dir = Path(camera_dir)
    cam_id = camera_id or cam_dir.name
    out_file = (
        Path(output_path)
        if output_path is not None
        else cam_dir / "suspected_intrusions.json"
    )

    extra_windows: list[tuple[float, float]] = []
    if session_config_path is not None and Path(session_config_path).exists():
        from gaze_analysis.config import load_session_config

        session_cfg = load_session_config(session_config_path)
        extra_windows = [
            (float(w.start_s), float(w.end_s))
            for w in session_cfg.extra_person_windows_for_camera(cam_id)
        ]

    frames_dir = cam_dir / "frames"
    index_csv = frames_dir / "frame_index.csv"
    if not index_csv.exists():
        write_suspected_intrusions(
            out_file, [], camera_id=cam_id, merge_existing=merge_into_output
        )
        return []

    idx_df = pd.read_csv(index_csv)
    if idx_df.empty:
        write_suspected_intrusions(
            out_file, [], camera_id=cam_id, merge_existing=merge_into_output
        )
        return []

    raw_rows = sorted(
        (
            (int(r.frame_idx), float(r.timestamp_s), str(r.image_name))
            for r in idx_df.itertuples(index=False)
        ),
        key=lambda row: row[1],
    )
    sampled = _subsample_frame_rows(raw_rows, sample_step_s=sample_step_s)

    # Load sampled BGR images in parallel (skip frames inside extra_person_windows).
    eligible = [
        (frame_idx, ts, frames_dir / image_name)
        for frame_idx, ts, image_name in sampled
        if not _is_excluded_timestamp(ts, extra_windows)
    ]
    loaded_meta: list[tuple[int, float]] = []
    loaded_imgs: list[np.ndarray] = []
    image_size: tuple[int, int] = (854, 480)
    if eligible:

        def _read_bgr(path: Path) -> np.ndarray | None:
            return cv2.imread(str(path))

        n_workers = min(8, len(eligible))
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                imgs_raw = list(pool.map(_read_bgr, [p for _, _, p in eligible]))
        else:
            imgs_raw = [_read_bgr(eligible[0][2])]
        for (frame_idx, ts, _), img in zip(eligible, imgs_raw):
            if img is None:
                continue
            image_size = (int(img.shape[1]), int(img.shape[0]))
            loaded_meta.append((frame_idx, ts))
            loaded_imgs.append(img)

    if not loaded_imgs:
        write_suspected_intrusions(
            out_file, [], camera_id=cam_id, merge_existing=merge_into_output
        )
        return []

    resolved = resolve_device(device)
    if resolved == "cuda":
        resolved = "cuda:0"

    det_model = load_awiros_rtdetrv4s(awiros_model, device=resolved)
    raw_dets = detect_persons_and_heads(
        det_model,
        loaded_imgs,
        score_thr=min(0.15, float(person_score_thr)),
        batch_size=batch_size,
        device=resolved,
    )

    # Only invoke SigLIP 2 on frames that actually have >= 3 raw person boxes.
    candidate_indices: list[int] = []
    per_frame_p_boxes: list[np.ndarray] = []
    per_frame_p_scores: list[np.ndarray] = []
    per_frame_h_boxes: list[np.ndarray] = []
    per_frame_h_scores: list[np.ndarray] = []

    for i, det in enumerate(raw_dets):
        boxes = det["boxes"]
        scores = det["scores"]
        labels = det["labels"]
        p_mask = (labels == PERSON_CLASS_ID) & (scores >= float(person_score_thr))
        h_mask = labels == HEAD_CLASS_ID
        p_boxes = boxes[p_mask]
        p_scores = scores[p_mask]
        per_frame_p_boxes.append(p_boxes)
        per_frame_p_scores.append(p_scores)
        per_frame_h_boxes.append(boxes[h_mask])
        per_frame_h_scores.append(scores[h_mask])
        if len(p_boxes) >= 3:
            candidate_indices.append(i)

    p_bank_by_frame: dict[int, np.ndarray] = {}
    margin_by_frame: dict[int, np.ndarray | None] = {}
    if candidate_indices:
        siglip = SigLIP2Backend(
            siglip2_model,
            device=resolved,
            half=resolved.startswith("cuda"),
            clutter_bank_thr=p_bank_thr,
        )
        p_bank_by_frame, margin_by_frame = score_candidate_frames_batched(
            siglip,
            loaded_imgs,
            per_frame_p_boxes,
            candidate_indices,
            pad_frac=0.10,
            batch_size=siglip_batch_size,
        )

    frame_inputs: list[FrameIntrusionInput] = []
    for i, (frame_idx, ts) in enumerate(loaded_meta):
        frame_inputs.append(
            FrameIntrusionInput(
                timestamp_s=ts,
                frame_idx=frame_idx,
                person_boxes=per_frame_p_boxes[i],
                person_scores=per_frame_p_scores[i],
                head_boxes=per_frame_h_boxes[i],
                head_scores=per_frame_h_scores[i],
                p_bank=p_bank_by_frame.get(i),
                margin=margin_by_frame.get(i),
            )
        )

    windows = detect_intrusion_windows_from_frame_detections(
        frame_inputs,
        camera_id=cam_id,
        image_size=image_size,
        extra_person_windows=extra_windows,
        p_bank_thr=p_bank_thr,
        min_margin=min_margin,
        person_score_thr=person_score_thr,
        dyad_max_ioa=dyad_max_ioa,
        stationary_std_frac=stationary_std_frac,
    )
    write_suspected_intrusions(
        out_file, windows, camera_id=cam_id, merge_existing=merge_into_output
    )
    return windows


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``python -m video_inference.intrusion_prescan``."""
    parser = argparse.ArgumentParser(
        prog="video-intrusion-prescan",
        description="Scan extracted frames for unexcluded 3+ person experimenter intrusions.",
    )
    parser.add_argument("--camera-dir", type=Path, default=None)
    parser.add_argument("--camera-id", type=str, default=None)
    parser.add_argument("--awiros-model", type=Path, default=None)
    parser.add_argument("--siglip2-model", type=Path, default=None)
    parser.add_argument("--session-config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--merge-inputs",
        type=Path,
        nargs="+",
        default=None,
        help=(
            "Atomically merge per-camera suspected intrusion JSON files into --output "
            "without running model inference."
        ),
    )
    parser.add_argument("--sample-step-s", type=float, default=DEFAULT_SAMPLE_STEP_S)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--p-bank-thr", type=float, default=DEFAULT_P_BANK_THR)
    parser.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN)
    parser.add_argument(
        "--person-score-thr", type=float, default=DEFAULT_PERSON_SCORE_THR
    )
    parser.add_argument("--dyad-max-ioa", type=float, default=DEFAULT_DYAD_MAX_IOA)
    parser.add_argument(
        "--stationary-std-frac", type=float, default=DEFAULT_STATIONARY_STD_FRAC
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--siglip-batch-size", type=int, default=DEFAULT_SIGLIP_BATCH_SIZE
    )
    parser.add_argument(
        "--merge-output",
        action="store_true",
        default=False,
        help="Merge this camera's windows into an existing shared JSON output file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for Phase-1 3-person intrusion pre-scan."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.merge_inputs:
        if args.output is None:
            parser.error("--output is required when using --merge-inputs")
        combined = merge_suspected_intrusion_files(args.merge_inputs, args.output)
        print(
            f"[intrusion-prescan] merged {len(args.merge_inputs)} file(s) -> "
            f"{len(combined)} suspected 3-person window(s)"
        )
        return
    missing = [
        flag
        for flag, val in (
            ("--camera-dir", args.camera_dir),
            ("--awiros-model", args.awiros_model),
            ("--siglip2-model", args.siglip2_model),
        )
        if val is None
    ]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    windows = run_intrusion_prescan(
        args.camera_dir,
        awiros_model=args.awiros_model,
        siglip2_model=args.siglip2_model,
        camera_id=args.camera_id,
        session_config_path=args.session_config,
        output_path=args.output,
        sample_step_s=args.sample_step_s,
        device=args.device,
        p_bank_thr=args.p_bank_thr,
        min_margin=args.min_margin,
        person_score_thr=args.person_score_thr,
        dyad_max_ioa=args.dyad_max_ioa,
        stationary_std_frac=args.stationary_std_frac,
        batch_size=args.batch_size,
        siglip_batch_size=args.siglip_batch_size,
        merge_into_output=args.merge_output,
    )
    cam_id = args.camera_id or args.camera_dir.name
    print(
        f"[intrusion-prescan] {cam_id}: found {len(windows)} suspected 3-person window(s)"
    )


if __name__ == "__main__":
    main()

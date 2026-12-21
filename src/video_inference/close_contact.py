"""Surgical close-contact refinement: Bidirectional SAM 2.1 + Mask-Gated ViTPose + RTS Kalman.

Handles overlapping/hugging parent-child dyads (and optional experimenter
distractor masks ``obj_id >= 2`` inside ``extra_person_windows``):

1. Bidirectional ``SAM 2.1`` (``Sam2VideoModel``, ``bfloat16``,
   ``video_storage_device="cpu"``) seeded from clean bookend frames and fused
   into mutually exclusive per-person pixel masks.
2. Mask-Gated ``ViTPose-plus-Large``: soft partner/distractor crop dimming
   (``alpha=0.25`` toward ImageNet mean on eroded other-person mask) plus
   heatmap partner suppression (``beta=0.85``) immediately before GPU DARK
   decoding.
3. Pure-NumPy Bone-Length & Velocity Outlier Gate + Zero-Lag Confidence-Weighted
   Bidirectional RTS Kalman Smoother (:func:`rts_smooth_keypoints`), usable
   either after SAM 2.1 or standalone on any COCO-17 pose sequence.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from video_inference.topdown_refine import (
    _MEAN,
    _center_scale,
    crop_people,
    decode_heatmaps,
    normalize_crops,
)

# COCO-17 anatomical limb & torso bones: (proximal, distal).
ANAT_BONES: tuple[tuple[int, int], ...] = (
    (5, 6),  # shoulders
    (5, 7),  # L upper arm
    (7, 9),  # L forearm
    (6, 8),  # R upper arm
    (8, 10),  # R forearm
    (5, 11),  # L torso
    (6, 12),  # R torso
    (11, 12),  # hips
    (11, 13),  # L thigh
    (13, 15),  # L shin
    (12, 14),  # R thigh
    (14, 16),  # R shin
)
HEAD_KPS: tuple[int, ...] = (0, 1, 2, 3, 4)
SHOULDER_KPS: tuple[int, ...] = (5, 6)
HIP_KPS: tuple[int, ...] = (11, 12)
IMAGENET_MEAN_RGB = np.array([m * 255.0 for m in _MEAN], dtype=np.float32)

DEFAULT_SAM2_MODEL = "facebook/sam2.1-hiera-large"
DEFAULT_VITPOSE_MODEL = "usyd-community/vitpose-plus-large"
DEFAULT_CROP_DIM_ALPHA = 0.25
DEFAULT_HM_SUPPRESS_BETA = 0.85
DEFAULT_BONE_RATIO_THRESH = 1.8
DEFAULT_VEL_BODY_H_THRESH = 0.6
DEFAULT_RTS_SIGMA = 3.0
DEFAULT_RTS_Q_ACC = 18.0
DEFAULT_RTS_MIN_CONF = 0.30
DEFAULT_RTS_MAX_BRIDGE_S = 1.0
DEFAULT_RTS_GAP_FACTOR = 1.5
DEFAULT_RTS_BBOX_MARGIN_FRAC = 0.05
DEFAULT_RTS_DT_S = 0.2
DEFAULT_MIN_SEED_HEIGHT_RATIO = 0.45


@dataclass
class Sam2WindowResult:
    """Outputs of bidirectional SAM 2.1 propagation on a close-contact window.

    Attributes:
        masks_excl: Mutually exclusive binary masks, shape ``(T, K, H, W)`` bool.
        fused_logits: Mean of forward and backward logits, shape ``(T, K, H, W)``.
        fwd_logits: Forward-pass logits, shape ``(T, K, H, W)``.
        bwd_logits: Backward-pass logits, shape ``(T, K, H, W)``.
        boxes: Tight ``xyxy`` boxes derived from ``masks_excl``, shape ``(T, K, 4)``.
        present: Presence flags per frame & object, shape ``(T, K)`` bool.
        obj_ids: Tuple of SAM object IDs matching axis 1 (``0`` = parent,
            ``1`` = child, ``>= 2`` = experimenter distractor masks).
        timing: Dict of wall-clock latency measurements.
    """

    masks_excl: np.ndarray
    fused_logits: np.ndarray
    fwd_logits: np.ndarray
    bwd_logits: np.ndarray
    boxes: np.ndarray
    present: np.ndarray
    obj_ids: tuple[int, ...]
    timing: dict[str, float | int]


def ensure_body_seed_box(
    box: Sequence[float] | np.ndarray,
    img_w: int,
    img_h: int,
    *,
    head_box: Sequence[float] | np.ndarray | None = None,
    partner_box: Sequence[float] | np.ndarray | None = None,
    min_height_ratio: float = DEFAULT_MIN_SEED_HEIGHT_RATIO,
) -> np.ndarray:
    """Expand a head-only/partial SAM 2.1 seed box to a safe body-proportion floor.

    During lap-hug or storybook occlusions, a detector can emit a tiny head-only
    person box. Seeding SAM 2.1 with that box traps the mask on the head. This
    helper checks the box height/width against optional ``partner_box`` height
    (``min_height_ratio * partner_h``), optional ``head_box`` proportions
    (``>= 3.0 * head_h``, ``>= 1.8 * head_w``), or a compact head-sized
    standalone fallback, expanding downward from the top edge and outward
    around the horizontal center, clamped to ``[0, img_w] x [0, img_h]``.

    Boxes that already meet the floor are returned unchanged (clamped to bounds).

    Args:
        box: Seed box ``(x1, y1, x2, y2)`` in pixels.
        img_w: Frame width in pixels.
        img_h: Frame height in pixels.
        head_box: Optional matched head box ``(x1, y1, x2, y2)`` in pixels.
        partner_box: Optional partner/adult person box ``(x1, y1, x2, y2)`` in
            pixels used to scale the minimum body height floor.
        min_height_ratio: Minimum ratio of seed box height to ``partner_box``
            height (default ``0.45``).

    Returns:
        ``(4,)`` float32 ``xyxy`` box clamped to ``[0, img_w] x [0, img_h]``.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Expected positive image size, got ({img_w}, {img_h}).")

    b = np.asarray(box, dtype=np.float64).reshape(4)
    x1, x2 = min(float(b[0]), float(b[2])), max(float(b[0]), float(b[2]))
    y1, y2 = min(float(b[1]), float(b[3])), max(float(b[1]), float(b[3]))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    ratio = max(0.0, float(min_height_ratio))
    target_h = bh
    target_w = bw

    if partner_box is not None:
        pb = np.asarray(partner_box, dtype=np.float64).reshape(4)
        partner_h = abs(float(pb[3]) - float(pb[1]))
        if partner_h > 1.0:
            target_h = max(target_h, ratio * partner_h)

    if head_box is not None:
        hb = np.asarray(head_box, dtype=np.float64).reshape(4)
        hx1, hx2 = min(float(hb[0]), float(hb[2])), max(float(hb[0]), float(hb[2]))
        hy1, hy2 = min(float(hb[1]), float(hb[3])), max(float(hb[1]), float(hb[3]))
        head_w = max(1.0, hx2 - hx1)
        head_h = max(1.0, hy2 - hy1)
        target_h = max(target_h, 3.0 * head_h)
        target_w = max(target_w, 1.8 * head_w)
        if target_h > bh or target_w > bw:
            y1 = min(y1, hy1)

    if partner_box is None and head_box is None:
        if bh < 1.5 * bw and bh < 0.25 * float(img_h):
            target_h = max(target_h, 2.8 * bh)
            target_w = max(target_w, 1.5 * bw)

    if target_h > bh:
        target_w = max(target_w, 0.55 * target_h)
        y2 = max(y2, y1 + target_h)

    if target_w > bw:
        cx = 0.5 * (x1 + x2)
        x1 = min(x1, cx - 0.5 * target_w)
        x2 = max(x2, cx + 0.5 * target_w)

    x1 = float(np.clip(x1, 0.0, float(img_w)))
    x2 = float(np.clip(x2, 0.0, float(img_w)))
    y1 = float(np.clip(y1, 0.0, float(img_h)))
    y2 = float(np.clip(y2, 0.0, float(img_h)))
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def build_seed_prompts(
    boxes_by_obj: Mapping[int, Sequence[float]],
    keypoints_by_obj: Mapping[int, np.ndarray] | None = None,
    *,
    obj_ids: Sequence[int] | None = None,
    min_point_dist_px: float = 16.0,
    kp_conf_thr: float = 0.35,
    image_size: tuple[int, int] | None = None,
    head_boxes_by_obj: Mapping[int, Sequence[float]] | None = None,
    min_body_height_ratio: float = DEFAULT_MIN_SEED_HEIGHT_RATIO,
) -> tuple[
    list[list[list[float]]],
    list[list[list[list[float]]]],
    list[list[list[int]]],
]:
    """Build SAM 2.1 box + positive-self / negative-other seed prompts.

    Supports both dyadic tracking (``obj_ids=[0, 1]``) and experimenter
    distractor masks (``obj_id >= 2``) inside ``extra_person_windows``.

    Args:
        boxes_by_obj: Mapping ``obj_id -> (x1, y1, x2, y2)`` in pixels.
        keypoints_by_obj: Optional mapping ``obj_id -> (17, 3)`` COCO keypoints.
        obj_ids: Ordered object IDs to include (defaults to sorted keys of
            ``boxes_by_obj``).
        min_point_dist_px: Drop any self-point closer than this distance (px)
            to another object's point so positive and negative prompts never
            collide.
        kp_conf_thr: Minimum keypoint confidence for head/shoulder/hip prompt
            points.
        image_size: Optional ``(img_w, img_h)``; when provided, applies
            :func:`ensure_body_seed_box` to each seed box so head-only partial
            boxes are expanded to a safe body-proportion floor.
        head_boxes_by_obj: Optional mapping ``obj_id -> (x1, y1, x2, y2)`` head
            boxes forwarded to :func:`ensure_body_seed_box` when ``image_size``
            is set.
        min_body_height_ratio: Ratio forwarded to :func:`ensure_body_seed_box`.

    Returns:
        ``(input_boxes, input_points, input_labels)`` shaped for
        ``Sam2VideoProcessor.add_inputs_to_inference_session``.
    """
    ordered_ids = (
        [int(oid) for oid in obj_ids]
        if obj_ids is not None
        else sorted(int(k) for k in boxes_by_obj)
    )
    if not ordered_ids:
        raise ValueError("boxes_by_obj must contain at least one object.")

    obj_boxes: list[list[float]] = []
    raw_self_pts: dict[int, list[list[float]]] = {}

    for oid in ordered_ids:
        box = [float(v) for v in boxes_by_obj[oid]]
        if len(box) != 4:
            raise ValueError(f"Expected 4 box coordinates for obj_id={oid}, got {box}.")
        if image_size is not None:
            img_w, img_h = int(image_size[0]), int(image_size[1])
            others = [boxes_by_obj[other] for other in ordered_ids if other != oid]
            partner = (
                max(others, key=lambda b: abs(float(b[3]) - float(b[1])))
                if others
                else None
            )
            hbox = None if head_boxes_by_obj is None else head_boxes_by_obj.get(oid)
            box = ensure_body_seed_box(
                box,
                img_w,
                img_h,
                head_box=hbox,
                partner_box=partner,
                min_height_ratio=min_body_height_ratio,
            ).tolist()
        obj_boxes.append(box)
        pts: list[list[float]] = []
        kps = None if keypoints_by_obj is None else keypoints_by_obj.get(oid)
        if kps is not None:
            kps_arr = np.asarray(kps, dtype=np.float64).reshape(-1, 3)
            for group in (HEAD_KPS, SHOULDER_KPS, HIP_KPS):
                vis = [
                    kps_arr[k, :2]
                    for k in group
                    if k < len(kps_arr)
                    and np.isfinite(kps_arr[k, :2]).all()
                    and kps_arr[k, 2] >= kp_conf_thr
                ]
                if vis:
                    pts.append(
                        [
                            float(np.mean([p[0] for p in vis])),
                            float(np.mean([p[1] for p in vis])),
                        ]
                    )
        if not pts:
            pts.append([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])])
        raw_self_pts[oid] = pts

    # Drop self-points too close to any other object's points.
    clean_self: dict[int, list[list[float]]] = {}
    for oid in ordered_ids:
        other_pts = [
            pt
            for other_id in ordered_ids
            if other_id != oid
            for pt in raw_self_pts[other_id]
        ]
        kept: list[list[float]] = []
        for pt in raw_self_pts[oid]:
            dists = [float(np.hypot(pt[0] - op[0], pt[1] - op[1])) for op in other_pts]
            if not dists or min(dists) >= min_point_dist_px:
                kept.append(pt)
        clean_self[oid] = kept if kept else raw_self_pts[oid][:1]

    pts_per_obj: list[list[list[float]]] = []
    lbls_per_obj: list[list[int]] = []
    for oid in ordered_ids:
        neg_pts = [
            pt
            for other_id in ordered_ids
            if other_id != oid
            for pt in clean_self[other_id]
        ]
        p_list = list(clean_self[oid]) + neg_pts
        l_list = [1] * len(clean_self[oid]) + [0] * len(neg_pts)
        pts_per_obj.append(p_list)
        lbls_per_obj.append(l_list)

    # SAM 2.1 requires an equal number of prompt points per object in one call.
    max_pts = max(len(p) for p in pts_per_obj)
    for idx in range(len(ordered_ids)):
        while len(pts_per_obj[idx]) < max_pts:
            pts_per_obj[idx].append(pts_per_obj[idx][0])
            lbls_per_obj[idx].append(lbls_per_obj[idx][0])

    return [obj_boxes], [pts_per_obj], [lbls_per_obj]


def fuse_bidirectional_masks(
    fwd_logits: np.ndarray,
    bwd_logits: np.ndarray,
    *,
    threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse forward & backward SAM 2.1 logits into mutually exclusive pixel masks.

    Works for ``K >= 2`` objects (e.g. parent=0, child=1, experimenter>=2).
    Each pixel is assigned exclusively to ``argmax_k fused[t, k, y, x]`` iff
    its fused logit exceeds ``threshold``.

    Args:
        fwd_logits: Forward logits, shape ``(T, K, H, W)``.
        bwd_logits: Backward logits, shape ``(T, K, H, W)``.
        threshold: Foreground logit threshold (default ``0.0``).

    Returns:
        ``(masks_excl, fused_logits)`` where ``masks_excl`` is ``(T, K, H, W)``
        boolean and mutually exclusive across axis 1.
    """
    fwd = np.asarray(fwd_logits, dtype=np.float32)
    bwd = np.asarray(bwd_logits, dtype=np.float32)
    if fwd.shape != bwd.shape or fwd.ndim != 4:
        raise ValueError(
            f"Expected matching 4D logit arrays (T, K, H, W), got {fwd.shape} and {bwd.shape}."
        )
    fused = 0.5 * (fwd + bwd)
    n_obj = fused.shape[1]
    winner = np.argmax(fused, axis=1)  # (T, H, W); ties go to lowest obj index
    max_val = np.max(fused, axis=1)  # (T, H, W)
    fg = max_val > float(threshold)
    masks_excl = np.stack([fg & (winner == k) for k in range(n_obj)], axis=1).astype(
        bool
    )
    return masks_excl, fused


def masks_to_boxes(
    masks_excl: np.ndarray,
    *,
    pad_px: int = 4,
    min_area: int = 25,
    min_side: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive tight ``xyxy`` bounding boxes from exclusive masks ``(T, K, H, W)``."""
    masks = np.asarray(masks_excl, dtype=bool)
    n_frames, n_obj, img_h, img_w = masks.shape
    boxes = np.full((n_frames, n_obj, 4), np.nan, dtype=np.float32)
    present = np.zeros((n_frames, n_obj), dtype=bool)
    for t in range(n_frames):
        for k in range(n_obj):
            mask = masks[t, k]
            if int(mask.sum()) < min_area:
                continue
            ys, xs = np.nonzero(mask)
            x1 = max(0, int(xs.min()) - pad_px)
            y1 = max(0, int(ys.min()) - pad_px)
            x2 = min(img_w - 1, int(xs.max()) + pad_px)
            y2 = min(img_h - 1, int(ys.max()) + pad_px)
            if (x2 - x1) >= min_side and (y2 - y1) >= min_side:
                boxes[t, k] = [float(x1), float(y1), float(x2), float(y2)]
                present[t, k] = True
    return boxes, present


def load_sam2_video(
    model_path: str | Path = DEFAULT_SAM2_MODEL,
    *,
    device: str = "cuda:0",
    dtype: Any | None = None,
) -> tuple[Any, Any]:
    """Load ``Sam2VideoModel`` and ``Sam2VideoProcessor`` (bfloat16 on CUDA)."""
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    on_cpu = str(device).startswith("cpu")
    use_dtype = (
        dtype if dtype is not None else (torch.float32 if on_cpu else torch.bfloat16)
    )
    local_only = Path(model_path).exists()
    proc = Sam2VideoProcessor.from_pretrained(
        str(model_path), local_files_only=local_only
    )
    model = (
        Sam2VideoModel.from_pretrained(
            str(model_path), local_files_only=local_only, dtype=use_dtype
        )
        .to(device)
        .eval()
    )
    return model, proc


def run_bidirectional_sam2(
    sam_model: Any,
    sam_proc: Any,
    imgs_rgb: Sequence[np.ndarray],
    seed_start_local: int,
    seed_end_local: int,
    prompt_start: tuple[Any, Any, Any],
    prompt_end: tuple[Any, Any, Any],
    *,
    obj_ids: Sequence[int] = (0, 1),
    obj_ids_end: Sequence[int] | None = None,
    device: str = "cuda:0",
    dtype: Any | None = None,
    mask_threshold: float = 0.0,
    video_storage_device: str | None = None,
) -> Sam2WindowResult:
    """Run SAM 2.1 forward from ``seed_start_local`` and backward from ``seed_end_local``.

    Supports both dyadic ``obj_ids=(0, 1)`` and experimenter distractors
    ``obj_ids=(0, 1, 2, ...)`` inside ``extra_person_windows``, including
    asymmetric 3P->2P windows via ``obj_ids_end`` when a distractor exits
    before ``seed_end_local``. Uses CUDA video storage/processing for compact
    CUDA windows (<= 120 frames) and reuses a single SAM 2.1 inference session
    via ``reset_tracking_data()`` when supported.
    """
    import torch

    n_frames = len(imgs_rgb)
    if n_frames == 0:
        raise ValueError("imgs_rgb must be non-empty.")
    img_h, img_w = int(imgs_rgb[0].shape[0]), int(imgs_rgb[0].shape[1])
    start_ids = [int(oid) for oid in obj_ids]
    end_ids = [
        int(oid) for oid in (obj_ids_end if obj_ids_end is not None else obj_ids)
    ]
    union_ids = sorted(set(start_ids) | set(end_ids))
    id_to_slot = {oid: idx for idx, oid in enumerate(union_ids)}
    n_obj = len(union_ids)

    on_cpu = str(device).startswith("cpu")
    use_dtype = (
        dtype if dtype is not None else (torch.float32 if on_cpu else torch.bfloat16)
    )
    if video_storage_device is not None:
        storage_dev = str(video_storage_device)
    else:
        storage_dev = device if (not on_cpu and n_frames <= 120) else "cpu"
    proc_dev = storage_dev

    # Initialize absent-object channels (e.g. exited distractor on backward pass)
    # to a negative logit so they stay background in mask fusion.
    fwd_logits = np.full((n_frames, n_obj, img_h, img_w), -10.0, dtype=np.float32)
    bwd_logits = np.full((n_frames, n_obj, img_h, img_w), -10.0, dtype=np.float32)

    video_list = list(imgs_rgb)
    shared_sess: Any = None

    def _acquire_session(reuse: bool) -> Any:
        nonlocal shared_sess
        if reuse and shared_sess is not None:
            reset_fn = getattr(shared_sess, "reset_tracking_data", None)
            if callable(reset_fn):
                reset_fn()
                return shared_sess
        shared_sess = sam_proc.init_video_session(
            video=video_list,
            inference_device=device,
            processing_device=proc_dev,
            video_storage_device=storage_dev,
            dtype=use_dtype,
        )
        return shared_sess

    def _run_one_pass(
        seed_idx: int,
        prompt: tuple[Any, Any, Any],
        pass_obj_ids: Sequence[int],
        primary_reverse: bool,
        target: np.ndarray,
        *,
        reuse_session: bool,
    ) -> float:
        t0 = time.perf_counter()
        sess = _acquire_session(reuse=reuse_session)
        boxes, pts, lbls = prompt
        # Pass a fresh list copy: transformers' Sam2VideoModel mutates/clears
        # the caller's obj_ids list in-place during propagation.
        sam_proc.add_inputs_to_inference_session(
            inference_session=sess,
            frame_idx=seed_idx,
            obj_ids=list(pass_obj_ids),
            input_boxes=boxes,
            input_points=pts,
            input_labels=lbls,
        )
        slot_indices = [id_to_slot[int(oid)] for oid in pass_obj_ids]
        with torch.inference_mode():
            _ = sam_model(inference_session=sess, frame_idx=seed_idx)
            for out in sam_model.propagate_in_video_iterator(
                inference_session=sess,
                start_frame_idx=seed_idx,
                reverse=primary_reverse,
            ):
                lg = sam_proc.post_process_masks(
                    [out.pred_masks], original_sizes=[[img_h, img_w]], binarize=False
                )[0]
                arr_lg = lg[:, 0].float().cpu().numpy()
                for src_i, dst_slot in enumerate(slot_indices):
                    target[out.frame_idx, dst_slot] = arr_lg[src_i]

            need_secondary = (
                (seed_idx < n_frames - 1) if primary_reverse else (seed_idx > 0)
            )
            if need_secondary:
                for out in sam_model.propagate_in_video_iterator(
                    inference_session=sess,
                    start_frame_idx=seed_idx,
                    reverse=not primary_reverse,
                ):
                    lg = sam_proc.post_process_masks(
                        [out.pred_masks],
                        original_sizes=[[img_h, img_w]],
                        binarize=False,
                    )[0]
                    arr_lg = lg[:, 0].float().cpu().numpy()
                    for src_i, dst_slot in enumerate(slot_indices):
                        target[out.frame_idx, dst_slot] = arr_lg[src_i]
        return time.perf_counter() - t0

    t_fwd = _run_one_pass(
        seed_start_local,
        prompt_start,
        start_ids,
        False,
        fwd_logits,
        reuse_session=False,
    )
    t_bwd = _run_one_pass(
        seed_end_local,
        prompt_end,
        end_ids,
        True,
        bwd_logits,
        reuse_session=True,
    )
    del shared_sess

    masks_excl, fused = fuse_bidirectional_masks(
        fwd_logits, bwd_logits, threshold=mask_threshold
    )
    boxes, present = masks_to_boxes(masks_excl)
    timing: dict[str, float | int] = {
        "n_frames": n_frames,
        "fwd_sec": round(t_fwd, 3),
        "bwd_sec": round(t_bwd, 3),
        "total_sec": round(t_fwd + t_bwd, 3),
        "ms_per_frame_bidir": round(1000.0 * (t_fwd + t_bwd) / n_frames, 2),
    }
    return Sam2WindowResult(
        masks_excl=masks_excl,
        fused_logits=fused,
        fwd_logits=fwd_logits,
        bwd_logits=bwd_logits,
        boxes=boxes,
        present=present,
        obj_ids=tuple(union_ids),
        timing=timing,
    )


# ---------------------------------------------------------------------------
# Mask-Gated ViTPose-plus-Large
# ---------------------------------------------------------------------------


def warp_mask_to_heatmap(
    mask_bool: np.ndarray,
    box_xyxy: np.ndarray,
    *,
    hm_w: int = 48,
    hm_h: int = 64,
) -> np.ndarray:
    """Warp a full-image ``(H, W)`` binary mask into ViTPose's ``(64, 48)`` heatmap space."""
    import cv2

    centers, scales = _center_scale(np.asarray(box_xyxy, dtype=np.float32)[None, :])
    center = centers[0]
    roi_w, roi_h = scales[0] * 200.0
    sx = (hm_w - 1.0) / max(float(roi_w), 1e-6)
    sy = (hm_h - 1.0) / max(float(roi_h), 1e-6)
    matrix = np.array(
        [
            [sx, 0.0, sx * (-float(center[0]) + 0.5 * float(roi_w))],
            [0.0, sy, sy * (-float(center[1]) + 0.5 * float(roi_h))],
        ],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        np.asarray(mask_bool, dtype=np.float32),
        matrix,
        (hm_w, hm_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def apply_crop_partner_dimming(
    image_rgb: np.ndarray,
    other_mask_bool: np.ndarray,
    *,
    alpha: float = DEFAULT_CROP_DIM_ALPHA,
    erode_kernel_size: int = 3,
) -> np.ndarray:
    """Gently blend eroded partner/distractor pixels toward ImageNet mean.

    ``img_out[eroded] = (1 - alpha) * img + alpha * IMAGENET_MEAN_RGB``.
    Preserves room context and contact-seam edges while visually suppressing
    the other person's limbs (proven ``alpha=0.25``).
    """
    import cv2

    img_out = np.asarray(image_rgb, dtype=np.float32).copy()
    mask_u8 = np.asarray(other_mask_bool, dtype=np.uint8)
    if erode_kernel_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_kernel_size, erode_kernel_size)
        )
        eroded = cv2.erode(mask_u8, kernel, iterations=1) > 0
    else:
        eroded = mask_u8 > 0
    if eroded.any():
        a = float(np.clip(alpha, 0.0, 1.0))
        img_out[eroded] = (1.0 - a) * img_out[eroded] + a * IMAGENET_MEAN_RGB
    return np.clip(img_out, 0.0, 255.0).astype(np.uint8)


def suppress_partner_heatmaps(
    heatmaps: Any,
    other_hm_mask: Any,
    *,
    beta: float = DEFAULT_HM_SUPPRESS_BETA,
) -> Any:
    """Suppress positive ViTPose heatmap activations inside partner/distractor mask.

    Works on both ``torch.Tensor`` and ``np.ndarray`` inputs of shape
    ``(N, K, 64, 48)`` with ``other_hm_mask`` of shape ``(N, 64, 48)`` or
    ``(N, 1, 64, 48)``.
    """
    b = float(np.clip(beta, 0.0, 1.0))
    if isinstance(heatmaps, np.ndarray):
        w = np.asarray(other_hm_mask, dtype=np.float32)
        if w.ndim == 3:
            w = w[:, None, :, :]
        suppress = 1.0 - b * np.clip(w, 0.0, 1.0)
        return np.where(heatmaps > 0.0, heatmaps * suppress, heatmaps).astype(
            np.float32
        )

    import torch

    hm = heatmaps.float()
    w = (
        other_hm_mask
        if isinstance(other_hm_mask, torch.Tensor)
        else torch.from_numpy(np.asarray(other_hm_mask, dtype=np.float32))
    )
    w = w.to(device=hm.device, dtype=torch.float32).clamp(0.0, 1.0)
    if w.ndim == 3:
        w = w.unsqueeze(1)
    suppress = 1.0 - b * w
    return torch.where(hm > 0.0, hm * suppress, hm)


def run_mask_gated_vitpose(
    vit_model: Any,
    imgs_rgb: Sequence[np.ndarray],
    masks_excl: np.ndarray,
    boxes: np.ndarray,
    present: np.ndarray,
    *,
    crop_dim_alpha: float = DEFAULT_CROP_DIM_ALPHA,
    hm_suppress_beta: float = DEFAULT_HM_SUPPRESS_BETA,
    target_obj_indices: Sequence[int] = (0, 1),
    batch_size: int = 32,
    device: str | None = None,
    needs_dataset_index: bool | None = None,
) -> np.ndarray:
    """Run Mask-Gated ViTPose-plus-Large on exclusive SAM 2.1 masks and boxes.

    For each target person index ``p`` (default ``0, 1`` = parent & child), the
    other-person suppression mask is the union of all ``masks_excl[t, q]`` with
    ``q != p`` — automatically suppressing both the partner AND any experimenter
    distractor mask (``q >= 2``).

    Returns:
        ``(T, len(target_obj_indices), 17, 3)`` float32 keypoints ``(x, y, score)``.
    """
    import torch

    n_frames = len(imgs_rgb)
    targets = [int(i) for i in target_obj_indices]
    kps_out = np.full((n_frames, len(targets), 17, 3), np.nan, dtype=np.float32)

    if device is None:
        try:
            device = str(next(vit_model.parameters()).device)
        except (AttributeError, StopIteration):
            device = "cpu"
    on_cpu = str(device).startswith("cpu")
    dtype = torch.float32 if on_cpu else torch.float16
    try:
        dtype = next(vit_model.parameters()).dtype
    except (AttributeError, StopIteration):
        pass

    if needs_dataset_index is None:
        needs_dataset_index = (
            "dataset_index" in inspect.signature(vit_model.forward).parameters
        )

    n_obj = masks_excl.shape[1]
    items: list[tuple[int, int, np.ndarray]] = []
    gated_crops: list[np.ndarray] = []
    other_hm_masks: list[np.ndarray] = []

    for t in range(n_frames):
        img = imgs_rgb[t]
        for out_slot, obj_idx in enumerate(targets):
            if obj_idx >= n_obj or not present[t, obj_idx]:
                continue
            box = boxes[t, obj_idx]
            other_indices = [q for q in range(n_obj) if q != obj_idx]
            if other_indices:
                m_other = np.any(masks_excl[t, other_indices], axis=0)
            else:
                m_other = np.zeros(masks_excl.shape[2:], dtype=bool)
            # Crop-only partner dimming: warp to 192x256 first so float32
            # erosion/blending runs on ~49k crop pixels instead of the full frame.
            crop_rgb = crop_people(img, box[None, :])[0]
            if m_other.any() and crop_dim_alpha > 0.0:
                crop_mask = (
                    warp_mask_to_heatmap(m_other, box, hm_w=192, hm_h=256) >= 0.5
                )
                crop_rgb = apply_crop_partner_dimming(
                    crop_rgb, crop_mask, alpha=crop_dim_alpha
                )
            items.append((t, out_slot, box))
            gated_crops.append(crop_rgb)
            other_hm_masks.append(warp_mask_to_heatmap(m_other, box))

    if not items:
        return kps_out

    all_boxes = np.stack([it[2] for it in items], axis=0)
    gated_arr = np.stack(gated_crops, axis=0)
    hm_mask_arr = np.stack(other_hm_masks, axis=0)
    step = max(1, int(batch_size))

    for start in range(0, len(items), step):
        end = min(len(items), start + step)
        b_boxes = all_boxes[start:end]
        kwargs: dict[str, Any] = {}
        if needs_dataset_index:
            kwargs["dataset_index"] = torch.zeros(
                end - start, dtype=torch.int64, device=device
            )
        with torch.inference_mode():
            crops_t = torch.from_numpy(gated_arr[start:end])
            if not on_cpu:
                crops_t = crops_t.pin_memory()
            pix = normalize_crops(crops_t, device, dtype)
            hm = vit_model(pixel_values=pix, **kwargs).heatmaps
            hm_sup = suppress_partner_heatmaps(
                hm, hm_mask_arr[start:end], beta=hm_suppress_beta
            )
            decoded = decode_heatmaps(hm_sup, b_boxes)
        for local_i, (t, out_slot, _) in enumerate(items[start:end]):
            kps_out[t, out_slot] = decoded[local_i]

    return kps_out


# ---------------------------------------------------------------------------
# Pure-NumPy Bone-Length & Velocity Outlier Gate + Bidirectional RTS Kalman
# ---------------------------------------------------------------------------


_HORIZONTAL_TORSO_BONES: frozenset[tuple[int, int]] = frozenset({(5, 6), (11, 12)})


def compute_reference_bone_lengths(
    kps: np.ndarray,
    boxes: np.ndarray | None = None,
    present: np.ndarray | None = None,
    *,
    conf_thr: float = 0.30,
) -> dict[tuple[int, int, int], float]:
    """Compute per-person clip 85th-percentile normalized COCO-17 bone lengths with anatomical floor."""
    kps_arr = np.asarray(kps, dtype=np.float32)
    n_frames, n_people = kps_arr.shape[0], kps_arr.shape[1]
    if present is None:
        present_arr = np.any(
            np.isfinite(kps_arr[..., 0]) & (kps_arr[..., 2] >= 0.05), axis=-1
        )
    else:
        present_arr = np.asarray(present, dtype=bool)
    boxes_arr = None if boxes is None else np.asarray(boxes, dtype=np.float64)

    ref: dict[tuple[int, int, int], float] = {}
    for p in range(n_people):
        pres_p = present_arr[:, p]
        kp_p = kps_arr[:, p].astype(np.float64, copy=False)
        box_valid = np.zeros(n_frames, dtype=bool)
        bh_arr = np.zeros(n_frames, dtype=np.float64)
        bw_arr = np.zeros(n_frames, dtype=np.float64)
        if boxes_arr is not None:
            bp = boxes_arr[:, p]
            box_valid = pres_p & np.all(np.isfinite(bp), axis=1)
            bh_arr = bp[:, 3] - bp[:, 1]
            bw_arr = bp[:, 2] - bp[:, 0]
            h_vals = bh_arr[box_valid & (bh_arr > 1.0)]
            w_vals = bw_arr[box_valid & (bw_arr > 1.0)]
        else:
            h_vals = np.zeros(0, dtype=np.float64)
            w_vals = np.zeros(0, dtype=np.float64)

        kp_spans: np.ndarray | None = None
        if h_vals.size == 0:
            vis = (
                pres_p[:, None]
                & np.isfinite(kp_p[:, :, 1])
                & (kp_p[:, :, 2] >= conf_thr)
            )
            vis_cnt = np.sum(vis, axis=1)
            has_span = vis_cnt >= 2
            kp_spans = np.zeros(n_frames, dtype=np.float64)
            if np.any(has_span):
                ys_hi = np.where(vis, kp_p[:, :, 1], -np.inf).max(axis=1)
                ys_lo = np.where(vis, kp_p[:, :, 1], np.inf).min(axis=1)
                kp_spans = np.where(has_span, ys_hi - ys_lo, 0.0)
                h_vals = kp_spans[kp_spans > 1.0] * 1.2

        med_h = float(np.median(h_vals)) if h_vals.size > 0 else 120.0
        med_w = float(np.median(w_vals)) if w_vals.size > 0 else max(0.5 * med_h, 1.0)

        frame_scale = np.ones(n_frames, dtype=np.float64)
        if boxes_arr is not None:
            if np.any(box_valid):
                sc = np.maximum(
                    1.0,
                    np.maximum(bh_arr / max(med_h, 1.0), bw_arr / max(med_w, 1.0)),
                )
                frame_scale = np.where(box_valid, sc, 1.0)
        else:
            if kp_spans is None:
                vis = (
                    pres_p[:, None]
                    & np.isfinite(kp_p[:, :, 1])
                    & (kp_p[:, :, 2] >= conf_thr)
                )
                has_span = np.sum(vis, axis=1) >= 2
                kp_spans = np.zeros(n_frames, dtype=np.float64)
                if np.any(has_span):
                    ys_hi = np.where(vis, kp_p[:, :, 1], -np.inf).max(axis=1)
                    ys_lo = np.where(vis, kp_p[:, :, 1], np.inf).min(axis=1)
                    kp_spans = np.where(has_span, ys_hi - ys_lo, 0.0)
            ok_sp = kp_spans > 1.0
            if np.any(ok_sp):
                frame_scale = np.where(
                    ok_sp, np.maximum(1.0, (kp_spans * 1.2) / max(med_h, 1.0)), 1.0
                )

        kp_fin = np.isfinite(kp_p[:, :, 0]) & np.isfinite(kp_p[:, :, 1])
        kp_conf_ok = kp_p[:, :, 2] >= conf_thr
        for u, v in ANAT_BONES:
            ok_uv = (
                pres_p
                & kp_fin[:, u]
                & kp_fin[:, v]
                & kp_conf_ok[:, u]
                & kp_conf_ok[:, v]
            )
            if int(ok_uv.sum()) >= 5:
                raw_len = np.hypot(
                    kp_p[ok_uv, u, 0] - kp_p[ok_uv, v, 0],
                    kp_p[ok_uv, u, 1] - kp_p[ok_uv, v, 1],
                )
                ref_len = float(np.percentile(raw_len / frame_scale[ok_uv], 85))
            else:
                ref_len = 0.22 * med_h
            floor_frac = 0.22 if (u, v) in _HORIZONTAL_TORSO_BONES else 0.08
            ref[(p, u, v)] = max(ref_len, floor_frac * med_h)
    return ref


def _split_time_segments(
    n_frames: int,
    *,
    timestamps_s: np.ndarray | None = None,
    frame_indices: np.ndarray | None = None,
    gap_factor: float = DEFAULT_RTS_GAP_FACTOR,
    default_dt: float = DEFAULT_RTS_DT_S,
) -> tuple[list[tuple[int, int]], float, np.ndarray]:
    """Partition frames into time-continuous segments split on true time/frame gaps.

    When ``timestamps_s`` is provided, splits wherever ``dt > gap_factor * median_dt``
    (or non-positive / non-finite). Otherwise, when ``frame_indices`` is provided,
    splits wherever ``frame_idx`` jumps by more than 1 (or is non-increasing).
    """
    if n_frames <= 0:
        return [], float(default_dt), np.zeros(0, dtype=np.float64)
    if n_frames == 1:
        return [(0, 1)], float(default_dt), np.zeros(1, dtype=np.float64)

    if timestamps_s is not None:
        ts = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
        if len(ts) != n_frames:
            raise ValueError(f"Expected timestamps_s length {n_frames}, got {len(ts)}.")
        dts = np.diff(ts)
        pos = dts[np.isfinite(dts) & (dts > 1e-6)]
        median_dt = float(np.median(pos)) if pos.size > 0 else float(default_dt)
        gap_thresh = float(gap_factor) * median_dt
        is_break = (~np.isfinite(dts)) | (dts <= 1e-6) | (dts > gap_thresh + 1e-9)
        dt_steps = np.zeros(n_frames, dtype=np.float64)
        dt_steps[1:] = np.where(is_break, 0.0, dts)
    elif frame_indices is not None:
        fidx = np.asarray(frame_indices, dtype=np.int64).reshape(-1)
        if len(fidx) != n_frames:
            raise ValueError(
                f"Expected frame_indices length {n_frames}, got {len(fidx)}."
            )
        dfs = np.diff(fidx)
        median_dt = float(default_dt)
        is_break = (dfs <= 0) | (dfs > 1)
        dt_steps = np.zeros(n_frames, dtype=np.float64)
        dt_steps[1:] = np.where(is_break, 0.0, median_dt)
    else:
        median_dt = float(default_dt)
        dt_steps = np.full(n_frames, median_dt, dtype=np.float64)
        dt_steps[0] = 0.0
        return [(0, n_frames)], median_dt, dt_steps

    break_idx = np.flatnonzero(is_break)
    segments: list[tuple[int, int]] = []
    start = 0
    for b in break_idx:
        end = int(b) + 1
        if end > start:
            segments.append((start, end))
        start = end
    if start < n_frames:
        segments.append((start, n_frames))
    return segments, median_dt, dt_steps


def _cv_transition_matrices(
    dt_ratio: float,
    q_acc: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build constant-velocity transition F(h) and process covariance Q(h)."""
    h = max(float(dt_ratio), 1e-3)
    h2 = h * h
    h3 = h2 * h
    h4 = h2 * h2
    f_mat = np.array(
        [
            [1.0, 0.0, h, 0.0],
            [0.0, 1.0, 0.0, h],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    q_mat = float(q_acc) * np.array(
        [
            [0.25 * h4, 0.0, 0.5 * h3, 0.0],
            [0.0, 0.25 * h4, 0.0, 0.5 * h3],
            [0.5 * h3, 0.0, h2, 0.0],
            [0.0, 0.5 * h3, 0.0, h2],
        ],
        dtype=np.float64,
    )
    return f_mat, q_mat


def _rts_smooth_continuous_segment(
    obs: np.ndarray,
    conf: np.ndarray,
    valid: np.ndarray,
    dt_ratios: np.ndarray,
    *,
    sigma: float,
    q_acc: float,
    out_dtype: Any = np.float32,
) -> np.ndarray:
    """Run exact decoupled 2x2 Joseph-form Kalman filter + RTS smoother on one segment.

    Because the 2D constant-velocity model has identical independent X and Y
    blocks ``[x, vx]`` and ``[y, vy]`` with diagonal measurement noise
    ``R = r_var * I_2`` and shared initial covariance ``diag(400, 100)``, both
    axes share a single symmetric 2x2 covariance ``(p00, p01, p11)``. Closed-form
    scalar 2x2 equations are mathematically identical to the 4x4 matrix version
    (to ``< 1e-13``) while eliminating per-frame 4x4 allocations and ``np.linalg.inv``.
    """
    n_frames = len(obs)
    if n_frames == 0:
        return obs.astype(out_dtype, copy=True)

    obs_fin = np.isfinite(obs[:, 0]) & np.isfinite(obs[:, 1])
    valid_eff = valid & obs_fin
    if not np.any(valid_eff):
        return obs.astype(out_dtype, copy=True)

    first_valid = int(np.argmax(valid_eff))
    sigma_sq = float(sigma) * float(sigma)
    q_a = float(q_acc)

    obs_x = obs[:, 0].tolist()
    obs_y = obs[:, 1].tolist()
    conf_l = conf.tolist()
    val_l = valid_eff.tolist()
    dt_l = dt_ratios.tolist()

    xf = [0.0] * n_frames
    vxf = [0.0] * n_frames
    yf = [0.0] * n_frames
    vyf = [0.0] * n_frames

    xp = [0.0] * n_frames
    vxp = [0.0] * n_frames
    yp = [0.0] * n_frames
    vyp = [0.0] * n_frames

    pf00 = [0.0] * n_frames
    pf01 = [0.0] * n_frames
    pf11 = [0.0] * n_frames

    pp00 = [0.0] * n_frames
    pp01 = [0.0] * n_frames
    pp11 = [0.0] * n_frames

    h_steps = [0.0] * n_frames

    x_cur = float(obs_x[first_valid])
    y_cur = float(obs_y[first_valid])
    vx_cur = 0.0
    vy_cur = 0.0
    p00_cur = 400.0
    p01_cur = 0.0
    p11_cur = 100.0

    for t in range(n_frames):
        if t == 0:
            x_pr = x_cur
            y_pr = y_cur
            vx_pr = vx_cur
            vy_pr = vy_cur
            q00 = p00_cur
            q01 = p01_cur
            q11 = p11_cur
        else:
            h = float(dt_l[t])
            if h < 1e-3:
                h = 1e-3
            h_steps[t] = h
            h2 = h * h
            h3 = h2 * h
            h4 = h2 * h2
            x_pr = x_cur + h * vx_cur
            vx_pr = vx_cur
            y_pr = y_cur + h * vy_cur
            vy_pr = vy_cur
            q00 = p00_cur + 2.0 * h * p01_cur + h2 * p11_cur + 0.25 * q_a * h4
            q01 = p01_cur + h * p11_cur + 0.5 * q_a * h3
            q11 = p11_cur + q_a * h2

        xp[t] = x_pr
        vxp[t] = vx_pr
        yp[t] = y_pr
        vyp[t] = vy_pr
        pp00[t] = q00
        pp01[t] = q01
        pp11[t] = q11

        if val_l[t]:
            c_raw = conf_l[t]
            c_val = c_raw if (c_raw == c_raw and c_raw > 0.05) else 0.05
            r_var = sigma_sq / (c_val * c_val)
            inv_s = 1.0 / (q00 + r_var)
            k0 = q00 * inv_s
            k1 = q01 * inv_s
            rx = obs_x[t] - x_pr
            ry = obs_y[t] - y_pr
            x_cur = x_pr + k0 * rx
            vx_cur = vx_pr + k1 * rx
            y_cur = y_pr + k0 * ry
            vy_cur = vy_pr + k1 * ry

            # Exact Joseph-form 2x2 symmetric covariance update.
            a = 1.0 - k0
            m00 = a * q00
            m01 = a * q01
            m10 = -k1 * q00 + q01
            m11 = -k1 * q01 + q11
            p00_cur = m00 * a + k0 * k0 * r_var
            p01_cur = -m00 * k1 + m01 + k0 * k1 * r_var
            p11_cur = -m10 * k1 + m11 + k1 * k1 * r_var
        else:
            x_cur = x_pr
            vx_cur = vx_pr
            y_cur = y_pr
            vy_cur = vy_pr
            p00_cur = q00
            p01_cur = q01
            p11_cur = q11

        xf[t] = x_cur
        vxf[t] = vx_cur
        yf[t] = y_cur
        vyf[t] = vy_cur
        pf00[t] = p00_cur
        pf01[t] = p01_cur
        pf11[t] = p11_cur

    out = np.empty((n_frames, 2), dtype=out_dtype)
    sx = xf[-1]
    svx = vxf[-1]
    sy = yf[-1]
    svy = vyf[-1]
    out[-1, 0] = sx
    out[-1, 1] = sy

    for t in range(n_frames - 2, -1, -1):
        t1 = t + 1
        h = h_steps[t1]
        a00 = pp00[t1] + 1e-6
        a01 = pp01[t1]
        a11 = pp11[t1] + 1e-6
        inv_det = 1.0 / (a00 * a11 - a01 * a01)

        f00 = pf00[t]
        f01 = pf01[t]
        f11 = pf11[t]
        b00 = f00 + h * f01
        b10 = f01 + h * f11

        c00 = (b00 * a11 - f01 * a01) * inv_det
        c01 = (-b00 * a01 + f01 * a00) * inv_det
        c10 = (b10 * a11 - f11 * a01) * inv_det
        c11 = (-b10 * a01 + f11 * a00) * inv_det

        dx = sx - xp[t1]
        dvx = svx - vxp[t1]
        dy = sy - yp[t1]
        dvy = svy - vyp[t1]

        sx = xf[t] + c00 * dx + c01 * dvx
        svx = vxf[t] + c10 * dx + c11 * dvx
        sy = yf[t] + c00 * dy + c01 * dvy
        svy = vyf[t] + c10 * dy + c11 * dvy

        out[t, 0] = sx
        out[t, 1] = sy

    return out


def rts_kalman_smooth_joint(
    obs_xy: np.ndarray,
    obs_conf: np.ndarray,
    valid_mask: np.ndarray,
    *,
    sigma: float = DEFAULT_RTS_SIGMA,
    q_acc: float = DEFAULT_RTS_Q_ACC,
    timestamps_s: np.ndarray | None = None,
    frame_indices: np.ndarray | None = None,
    gap_factor: float = DEFAULT_RTS_GAP_FACTOR,
) -> np.ndarray:
    """Zero-lag confidence-weighted bidirectional RTS Kalman smoother (constant velocity 2D).

    Pure-NumPy forward Joseph-form Kalman filter followed by Rauch-Tung-Striebel
    backward smoothing pass. Measurement variance scales inversely with
    ``conf^2`` (``R = (sigma / max(conf, 0.05))^2 * I``). Splits independently
    across true time gaps (``dt > gap_factor * median_dt`` when ``timestamps_s``
    is supplied, else ``frame_idx`` gaps ``> 1``) so dynamics never coast across
    block or exclusion boundaries.

    Args:
        obs_xy: Observed ``(T, 2)`` coordinates.
        obs_conf: Observed ``(T,)`` confidences.
        valid_mask: Boolean ``(T,)`` mask of accepted observations.
        sigma: Base measurement noise std in pixels at confidence 1.0.
        q_acc: Process acceleration variance in ``px^2 / frame^4``.
        timestamps_s: Optional ``(T,)`` frame timestamps in seconds.
        frame_indices: Optional ``(T,)`` integer frame indices used when
            ``timestamps_s`` is not provided.
        gap_factor: Split smoothing whenever ``dt > gap_factor * median_dt``.

    Returns:
        Smoothed ``(T, 2)`` float32 trajectory.
    """
    obs = np.asarray(obs_xy, dtype=np.float64)
    conf = np.asarray(obs_conf, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    n_frames = len(obs)
    if n_frames == 0 or int(valid.sum()) == 0:
        return obs.astype(np.float32, copy=True)

    segments, median_dt, dt_steps = _split_time_segments(
        n_frames,
        timestamps_s=timestamps_s,
        frame_indices=frame_indices,
        gap_factor=gap_factor,
    )
    dt_ratios = dt_steps / max(median_dt, 1e-6)
    out = obs.astype(np.float32, copy=True)
    for seg_s, seg_e in segments:
        out[seg_s:seg_e] = _rts_smooth_continuous_segment(
            obs[seg_s:seg_e],
            conf[seg_s:seg_e],
            valid[seg_s:seg_e],
            dt_ratios[seg_s:seg_e],
            sigma=sigma,
            q_acc=q_acc,
        )
    return out


def _find_invalid_runs(valid_seg: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open ``(start, end)`` runs where ``valid_seg`` is False."""
    runs: list[tuple[int, int]] = []
    n = len(valid_seg)
    i = 0
    while i < n:
        if valid_seg[i]:
            i += 1
            continue
        start = i
        while i < n and not valid_seg[i]:
            i += 1
        runs.append((start, i))
    return runs


def _split_person_jump_segments(
    time_segments: list[tuple[int, int]],
    present_p: np.ndarray,
    boxes_p: np.ndarray | None,
    kps_p: np.ndarray,
    valid_p: np.ndarray,
    frame_h: np.ndarray,
    *,
    bbox_jump_diag_frac: float = 0.65,
    pose_jump_h_frac: float = 0.65,
) -> list[tuple[int, int]]:
    """Split time segments on whole-body track jumps (e.g. ID swaps / camera cuts).

    Without splitting on whole-body discontinuities, a bidirectional constant-velocity
    RTS smoother smears and Gibbs-rings every joint (including the head) by 50-80 px
    across a 1-frame track swap while jump-gated bbox smoothing snaps cleanly.
    """
    out_segments: list[tuple[int, int]] = []
    for seg_s, seg_e in time_segments:
        cur_s = seg_s
        prev_t: int | None = None
        for t in range(seg_s, seg_e):
            if not present_p[t]:
                continue
            if prev_t is not None:
                jumped = False
                use_box = (
                    boxes_p is not None
                    and np.isfinite(boxes_p[prev_t]).all()
                    and np.isfinite(boxes_p[t]).all()
                )
                if use_box and boxes_p is not None:
                    b0 = boxes_p[prev_t]
                    b1 = boxes_p[t]
                    bw0 = max(float(b0[2] - b0[0]), 1.0)
                    bh0 = max(float(b0[3] - b0[1]), 1.0)
                    bw1 = max(float(b1[2] - b1[0]), 1.0)
                    bh1 = max(float(b1[3] - b1[1]), 1.0)
                    cx0, cy0 = 0.5 * (float(b0[0]) + float(b0[2])), 0.5 * (
                        float(b0[1]) + float(b0[3])
                    )
                    cx1, cy1 = 0.5 * (float(b1[0]) + float(b1[2])), 0.5 * (
                        float(b1[1]) + float(b1[3])
                    )
                    dist = float(np.hypot(cx1 - cx0, cy1 - cy0))
                    diag0 = max(float(np.hypot(bw0, bh0)), 1.0)
                    diag1 = max(float(np.hypot(bw1, bh1)), 1.0)
                    min_diag = min(diag0, diag1)
                    area0 = max(bw0 * bh0, 1.0)
                    area1 = max(bw1 * bh1, 1.0)
                    area_ratio = max(area0 / area1, area1 / area0)
                    ix1 = max(float(b0[0]), float(b1[0]))
                    iy1 = max(float(b0[1]), float(b1[1]))
                    ix2 = min(float(b0[2]), float(b1[2]))
                    iy2 = min(float(b0[3]), float(b1[3]))
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    box_jumped = (
                        dist > bbox_jump_diag_frac * min_diag
                        or (
                            inter <= 0.0
                            and dist > 0.50 * min(max(bw0, bh0), max(bw1, bh1))
                        )
                        or (area_ratio > 2.5 and dist > 0.35 * min_diag)
                    )
                    if box_jumped:
                        # Avoid splitting on a single-frame detector box shrink
                        # around a completely stationary skeleton (e.g. partial crop).
                        both_v = valid_p[prev_t] & valid_p[t]
                        if int(both_v.sum()) >= 3:
                            d_all = np.hypot(
                                kps_p[t, both_v, 0] - kps_p[prev_t, both_v, 0],
                                kps_p[t, both_v, 1] - kps_p[prev_t, both_v, 1],
                            )
                            if float(np.median(d_all)) >= 0.15 * min_diag:
                                jumped = True
                        else:
                            jumped = True
                else:
                    both_v = valid_p[prev_t] & valid_p[t]
                    if int(both_v.sum()) >= 3:
                        d_all = np.hypot(
                            kps_p[t, both_v, 0] - kps_p[prev_t, both_v, 0],
                            kps_p[t, both_v, 1] - kps_p[prev_t, both_v, 1],
                        )
                        med_jump = float(np.median(d_all))
                        ref_h = max(float(frame_h[prev_t]), float(frame_h[t]), 1.0)
                        if med_jump > pose_jump_h_frac * ref_h:
                            jumped = True
                if jumped:
                    if t > cur_s:
                        out_segments.append((cur_s, t))
                    cur_s = t
            prev_t = t
        if seg_e > cur_s:
            out_segments.append((cur_s, seg_e))
    return out_segments


def _split_bridgeable_subsegments(
    seg_s: int,
    seg_e: int,
    valid_joint: np.ndarray,
    *,
    timestamps_s: np.ndarray | None,
    median_dt: float,
    max_bridge_s: float,
) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """Split a time-continuous segment into sub-segments that only bridge short gaps.

    An interior invalid run ``[a, b)`` is bridgeable iff its missing duration is
    at most ``max_bridge_s`` AND it is flanked by at least 2 valid frames on
    both sides within its continuous sub-segment. Leading/trailing invalid
    frames and any unbridgeable gaps are excluded so RTS never coasts across
    long occlusions or sparse blips.
    """
    seg_valid = valid_joint[seg_s:seg_e]
    valid_rel = np.flatnonzero(seg_valid)
    if valid_rel.size == 0:
        return []

    first_v = seg_s + int(valid_rel[0])
    last_v = seg_s + int(valid_rel[-1])

    # 1) First split on any interior invalid run exceeding max_bridge_s.
    coarse: list[tuple[int, int]] = []
    cur_start = first_v
    for r_start, r_end in _find_invalid_runs(valid_joint[first_v : last_v + 1]):
        ga = first_v + r_start
        gb = first_v + r_end
        if timestamps_s is not None:
            gap_s = max(0.0, float(timestamps_s[gb] - timestamps_s[ga - 1]) - median_dt)
        else:
            gap_s = float(gb - ga) * median_dt
        if gap_s > float(max_bridge_s) + 1e-6:
            if ga > cur_start:
                coarse.append((cur_start, ga))
            cur_start = gb
    if last_v + 1 > cur_start:
        coarse.append((cur_start, last_v + 1))

    # 2) Within each coarse piece, require >= 2 valid frames on both sides of
    #    every bridged gap; split across any gap failing that flanking check.
    result: list[tuple[int, int, list[tuple[int, int]]]] = []
    queue = list(coarse)
    while queue:
        sub_s, sub_e = queue.pop(0)
        sub_valid = valid_joint[sub_s:sub_e]
        v_rel = np.flatnonzero(sub_valid)
        if v_rel.size == 0:
            continue
        sub_s_trim = sub_s + int(v_rel[0])
        sub_e_trim = sub_s + int(v_rel[-1]) + 1
        sub_valid = valid_joint[sub_s_trim:sub_e_trim]
        invalid_runs = _find_invalid_runs(sub_valid)
        bad_split: tuple[int, int] | None = None
        for r_start, r_end in invalid_runs:
            left_v = int(sub_valid[:r_start].sum())
            right_v = int(sub_valid[r_end:].sum())
            if left_v < 2 or right_v < 2:
                bad_split = (sub_s_trim + r_start, sub_s_trim + r_end)
                break
        if bad_split is not None:
            ga, gb = bad_split
            if ga > sub_s_trim:
                queue.insert(0, (sub_s_trim, ga))
            if sub_e_trim > gb:
                queue.insert(1 if ga > sub_s_trim else 0, (gb, sub_e_trim))
            continue
        bridge_runs = [(sub_s_trim + a, sub_s_trim + b) for a, b in invalid_runs]
        result.append((sub_s_trim, sub_e_trim, bridge_runs))

    return result


def rts_smooth_keypoints(
    kps_in: np.ndarray,
    boxes: np.ndarray | None = None,
    present: np.ndarray | None = None,
    *,
    masks_excl: np.ndarray | None = None,
    ref_bones: Mapping[tuple[int, int, int], float] | None = None,
    bone_ratio_thresh: float = DEFAULT_BONE_RATIO_THRESH,
    vel_body_h_thresh: float = DEFAULT_VEL_BODY_H_THRESH,
    sigma: float = DEFAULT_RTS_SIGMA,
    q_acc: float = DEFAULT_RTS_Q_ACC,
    min_conf: float = DEFAULT_RTS_MIN_CONF,
    mask_steal_conf_thr: float = 0.75,
    timestamps_s: np.ndarray | None = None,
    frame_indices: np.ndarray | None = None,
    max_bridge_s: float = DEFAULT_RTS_MAX_BRIDGE_S,
    gap_factor: float = DEFAULT_RTS_GAP_FACTOR,
    bbox_margin_frac: float = DEFAULT_RTS_BBOX_MARGIN_FRAC,
    score_override: np.ndarray | None = None,
    image_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Bone-length & velocity outlier gate + confidence-weighted bidirectional RTS smoother.

    Usable standalone (``masks_excl=None``) on any ``(T, P, 17, 3)`` or single-person
    ``(T, 17, 3)`` COCO-17 pose sequence, or after SAM 2.1 (with ``masks_excl``
    of shape ``(T, K, H, W)`` enabling mask-aware outlier attribution and deep
    partner-mask limb-steal rejection).

    Splits independently across true time gaps (``dt > gap_factor * median_dt``
    or ``frame_idx`` gaps ``> 1``) and caps interior bridging to ``max_bridge_s``
    seconds flanked by ``>= 2`` valid frames on each side, clamped to the
    person's bounding box plus margin. When ``image_size`` (or ``masks_excl``)
    is provided, all smoothed valid and bridged coordinates are additionally
    clamped to ``[0, W - 1] x [0, H - 1]`` so constant-velocity smoothing can
    never push edge joints out of bounds. Bridged joints never have their
    confidence promoted above ``min_conf``, and unbridged invalid frames keep
    their original finite coordinates and low confidence untouched.

    Args:
        kps_in: Input keypoints ``(T, P, 17, 3)`` or ``(T, 17, 3)`` as ``(x, y, conf)``.
        boxes: Optional ``(T, P, 4)`` or ``(T, 4)`` ``xyxy`` bounding boxes.
        present: Optional ``(T, P)`` or ``(T,)`` boolean presence mask.
        masks_excl: Optional ``(T, K, H, W)`` exclusive person/distractor masks.
        ref_bones: Optional precomputed reference bone lengths ``(p, u, v) -> px``.
        bone_ratio_thresh: Reject a bone longer than ``bone_ratio_thresh * ref_len``.
        vel_body_h_thresh: Reject a 1-frame teleport larger than
            ``vel_body_h_thresh * median_body_height``.
        sigma: RTS Kalman base observation std (px at conf=1.0).
        q_acc: RTS Kalman process acceleration variance.
        min_conf: Minimum keypoint visibility/confidence to treat as an observation
            (default ``0.30``).
        mask_steal_conf_thr: When ``masks_excl`` is provided, joints landing deep
            inside another person's eroded mask with confidence below this value
            are rejected and bridged by RTS.
        timestamps_s: Optional ``(T,)`` timestamps in seconds for time-gap splitting
            and ``max_bridge_s`` duration gating.
        frame_indices: Optional ``(T,)`` integer frame indices used to split gaps
            when ``timestamps_s`` is not supplied.
        max_bridge_s: Maximum interior invalid gap duration (seconds) to bridge
            with RTS (default ``1.0``).
        gap_factor: Split continuous time segments when ``dt > gap_factor * median_dt``.
        bbox_margin_frac: Fractional bbox margin added when clamping bridged interior
            coordinates (default ``0.05``).
        score_override: Optional ``(T, P, 17)`` or ``(T, 17)`` visibility scores
            used for gating and Kalman weighting instead of ``kps_in[..., 2]`` while
            preserving ``kps_in[..., 2]`` in the output.
        image_size: Optional frame ``(width, height)`` in pixels. When supplied
            (or inferred from ``masks_excl``), clamps all smoothed valid and
            bridged coordinates to ``[0, W - 1] x [0, H - 1]``.

    Returns:
        ``(kps_out, stats)`` matching ``kps_in.shape`` and a dict counting
        ``bone_outliers``, ``vel_outliers``, ``mask_steal_outliers``, and
        ``total_joint_frames``.
    """
    arr = np.asarray(kps_in, dtype=np.float32)
    squeeze_person = arr.ndim == 3
    if squeeze_person:
        arr = arr[:, None, :, :]
        boxes_arr = (
            None if boxes is None else np.asarray(boxes, dtype=np.float32)[:, None, :]
        )
        present_arr = (
            None if present is None else np.asarray(present, dtype=bool)[:, None]
        )
        score_arr = (
            None
            if score_override is None
            else np.asarray(score_override, dtype=np.float32)[:, None, :]
        )
    elif arr.ndim == 4:
        boxes_arr = None if boxes is None else np.asarray(boxes, dtype=np.float32)
        present_arr = None if present is None else np.asarray(present, dtype=bool)
        score_arr = (
            None
            if score_override is None
            else np.asarray(score_override, dtype=np.float32)
        )
    else:
        raise ValueError(
            f"Expected kps_in shape (T, 17, 3) or (T, P, 17, 3), got {arr.shape}."
        )

    n_frames, n_people, n_joints, _ = arr.shape
    gate_conf = arr[..., 2] if score_arr is None else score_arr
    if gate_conf.shape != (n_frames, n_people, n_joints):
        raise ValueError(
            f"Expected score_override shape {(n_frames, n_people, n_joints)}, "
            f"got {gate_conf.shape}."
        )
    gate_conf_clean = np.where(np.isfinite(gate_conf), gate_conf, 0.0).astype(
        np.float32
    )

    if present_arr is None:
        present_arr = np.any(
            np.isfinite(arr[..., 0])
            & np.isfinite(arr[..., 1])
            & (gate_conf_clean >= min_conf),
            axis=-1,
        )

    ts_arr = (
        None
        if timestamps_s is None
        else np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    )
    time_segments, median_dt, dt_steps = _split_time_segments(
        n_frames,
        timestamps_s=ts_arr,
        frame_indices=frame_indices,
        gap_factor=gap_factor,
    )
    dt_ratios = dt_steps / max(median_dt, 1e-6)

    if ref_bones is not None:
        bones_map = dict(ref_bones)
    else:
        kps_for_bones = arr.copy()
        kps_for_bones[..., 2] = gate_conf_clean
        bones_map = compute_reference_bone_lengths(
            kps_for_bones, boxes_arr, present_arr, conf_thr=max(float(min_conf), 0.30)
        )

    has_masks = masks_excl is not None
    masks_arr = np.asarray(masks_excl, dtype=bool) if has_masks else None
    img_h = int(masks_arr.shape[2]) if masks_arr is not None else 0
    img_w = int(masks_arr.shape[3]) if masks_arr is not None else 0

    clamp_max_x: float | None = None
    clamp_max_y: float | None = None
    if image_size is not None and int(image_size[0]) > 0 and int(image_size[1]) > 0:
        clamp_max_x = float(int(image_size[0]) - 1)
        clamp_max_y = float(int(image_size[1]) - 1)
    elif img_w > 0 and img_h > 0:
        clamp_max_x = float(img_w - 1)
        clamp_max_y = float(img_h - 1)

    kps_out = arr.copy()
    stats: dict[str, int] = {
        "bone_outliers": 0,
        "vel_outliers": 0,
        "mask_steal_outliers": 0,
        "total_joint_frames": 0,
    }
    bridged_conf_cap = max(0.0, float(min_conf) - 1e-3)
    vel_thr_f = float(vel_body_h_thresh)
    bone_thr_f = float(bone_ratio_thresh)

    for p in range(n_people):
        pres_p = present_arr[:, p]
        kp_p = arr[:, p]
        gc_p = gate_conf_clean[:, p]
        bp = (
            None
            if boxes_arr is None
            else boxes_arr[:, p].astype(np.float64, copy=False)
        )

        if bp is not None:
            box_ok = pres_p & np.all(np.isfinite(bp), axis=1)
            bh_all = bp[:, 3] - bp[:, 1]
            bw_all = bp[:, 2] - bp[:, 0]
            h_vals = bh_all[box_ok]
            w_vals = bw_all[box_ok & (bw_all > 1.0)]
        else:
            box_ok = np.zeros(n_frames, dtype=bool)
            bh_all = np.zeros(n_frames, dtype=np.float64)
            bw_all = np.zeros(n_frames, dtype=np.float64)
            h_vals = np.zeros(0, dtype=np.float64)
            w_vals = np.zeros(0, dtype=np.float64)

        kp_spans: np.ndarray | None = None
        if h_vals.size == 0:
            vis = pres_p[:, None] & np.isfinite(kp_p[:, :, 1]) & (gc_p >= 0.30)
            has_sp = np.sum(vis, axis=1) >= 2
            kp_spans = np.zeros(n_frames, dtype=np.float64)
            if np.any(has_sp):
                ys_hi = np.where(vis, kp_p[:, :, 1], -np.inf).max(axis=1)
                ys_lo = np.where(vis, kp_p[:, :, 1], np.inf).min(axis=1)
                kp_spans = np.where(has_sp, ys_hi - ys_lo, 0.0)
                h_vals = kp_spans[kp_spans > 1.0] * 1.2

        med_h = float(np.median(h_vals)) if h_vals.size > 0 else 120.0
        med_w = float(np.median(w_vals)) if w_vals.size > 0 else max(0.5 * med_h, 1.0)
        frame_h = np.full(n_frames, med_h, dtype=np.float64)
        frame_w = np.full(n_frames, med_w, dtype=np.float64)
        if bp is not None:
            frame_h = np.where(
                box_ok & (bh_all > 1.0), np.maximum(med_h, bh_all), med_h
            )
            frame_w = np.where(
                box_ok & (bw_all > 1.0), np.maximum(med_w, bw_all), med_w
            )
        else:
            if kp_spans is None:
                vis = pres_p[:, None] & np.isfinite(kp_p[:, :, 1]) & (gc_p >= 0.30)
                has_sp = np.sum(vis, axis=1) >= 2
                kp_spans = np.zeros(n_frames, dtype=np.float64)
                if np.any(has_sp):
                    ys_hi = np.where(vis, kp_p[:, :, 1], -np.inf).max(axis=1)
                    ys_lo = np.where(vis, kp_p[:, :, 1], np.inf).min(axis=1)
                    kp_spans = np.where(has_sp, ys_hi - ys_lo, 0.0)
            frame_h = np.where(kp_spans > 1.0, np.maximum(med_h, kp_spans * 1.2), med_h)

        valid = (
            pres_p[:, None]
            & np.isfinite(kp_p[:, :, 0])
            & np.isfinite(kp_p[:, :, 1])
            & (gc_p >= min_conf)
        )
        stats["total_joint_frames"] += int(valid.sum())

        person_segments = _split_person_jump_segments(
            time_segments,
            pres_p,
            None if boxes_arr is None else boxes_arr[:, p, :],
            kp_p[:, :, :2],
            valid,
            frame_h,
        )

        # 1) Velocity / 1-frame teleport gate within each jump-free time segment.
        #    Triangle inequality fast-skip: if every consecutive valid step in a
        #    segment is <= vel_thr * min(frame_h[t], frame_h[t+1]), 0 outliers exist.
        vel_limit = vel_thr_f * frame_h
        for seg_s, seg_e in person_segments:
            if seg_e - seg_s < 2:
                continue
            seg_pts = kp_p[seg_s:seg_e, :, :2].astype(np.float64, copy=False)
            seg_val = valid[seg_s:seg_e]
            pair_ok = seg_val[:-1] & seg_val[1:]
            step_d = np.where(
                pair_ok,
                np.hypot(
                    np.where(pair_ok, seg_pts[1:, :, 0] - seg_pts[:-1, :, 0], 0.0),
                    np.where(pair_ok, seg_pts[1:, :, 1] - seg_pts[:-1, :, 1], 0.0),
                ),
                0.0,
            )
            min_lim = np.minimum(
                vel_limit[seg_s : seg_e - 1], vel_limit[seg_s + 1 : seg_e]
            )[:, None]
            has_cand_k = np.any(step_d > min_lim, axis=0)
            for k in np.flatnonzero(has_cand_k).tolist():
                pts_k = kp_p[:, k, :2]
                for t in range(seg_s, seg_e):
                    if not valid[t, k]:
                        continue
                    prev_t = t - 1 if (t > seg_s and valid[t - 1, k]) else None
                    next_t = t + 1 if (t < seg_e - 1 and valid[t + 1, k]) else None
                    if prev_t is not None and next_t is not None:
                        mx = 0.5 * (float(pts_k[prev_t, 0]) + float(pts_k[next_t, 0]))
                        my = 0.5 * (float(pts_k[prev_t, 1]) + float(pts_k[next_t, 1]))
                        dist = float(
                            np.hypot(float(pts_k[t, 0]) - mx, float(pts_k[t, 1]) - my)
                        )
                    elif prev_t is not None:
                        dist = float(
                            np.hypot(
                                float(pts_k[t, 0]) - float(pts_k[prev_t, 0]),
                                float(pts_k[t, 1]) - float(pts_k[prev_t, 1]),
                            )
                        )
                    elif next_t is not None:
                        dist = float(
                            np.hypot(
                                float(pts_k[t, 0]) - float(pts_k[next_t, 0]),
                                float(pts_k[t, 1]) - float(pts_k[next_t, 1]),
                            )
                        )
                    else:
                        dist = 0.0
                    if dist > vel_limit[t]:
                        valid[t, k] = False
                        stats["vel_outliers"] += 1

        # Precompute union of all OTHER masks (partner + any experimenter distractor).
        other_masks: np.ndarray | None = None
        if masks_arr is not None and masks_arr.shape[1] > 1:
            other_idx = [q for q in range(masks_arr.shape[1]) if q != p]
            other_masks = np.any(masks_arr[:, other_idx], axis=1)  # (T, H, W)

        # 2) Perspective-scaled bone-length outlier gate (> bone_ratio_thresh * ref_len * scale_t).
        #    Vectorized over t per bone, preserving exact sequential ANAT_BONES order.
        scale_t = np.maximum(
            1.0,
            np.maximum(frame_h / max(med_h, 1.0), frame_w / max(med_w, 1.0)),
        )
        for u, v in ANAT_BONES:
            if u >= n_joints or v >= n_joints:
                continue
            ok_uv = pres_p & valid[:, u] & valid[:, v]
            if not np.any(ok_uv):
                continue
            idx_uv = np.flatnonzero(ok_uv)
            dist_uv = np.hypot(
                kp_p[idx_uv, u, 0].astype(np.float64)
                - kp_p[idx_uv, v, 0].astype(np.float64),
                kp_p[idx_uv, u, 1].astype(np.float64)
                - kp_p[idx_uv, v, 1].astype(np.float64),
            )
            base_ref = bones_map.get((p, u, v), 0.22 * med_h)
            bad_rel = dist_uv > (bone_thr_f * base_ref * scale_t[idx_uv])
            if not np.any(bad_rel):
                continue
            for t in idx_uv[bad_rel].tolist():
                u_in_other = False
                v_in_other = False
                if other_masks is not None and img_h > 0 and img_w > 0:
                    ux = int(np.clip(round(float(kp_p[t, u, 0])), 0, img_w - 1))
                    uy = int(np.clip(round(float(kp_p[t, u, 1])), 0, img_h - 1))
                    vx = int(np.clip(round(float(kp_p[t, v, 0])), 0, img_w - 1))
                    vy = int(np.clip(round(float(kp_p[t, v, 1])), 0, img_h - 1))
                    u_in_other = bool(other_masks[t, uy, ux])
                    v_in_other = bool(other_masks[t, vy, vx])
                if u_in_other and not v_in_other:
                    valid[t, u] = False
                elif v_in_other and not u_in_other:
                    valid[t, v] = False
                elif float(gc_p[t, u]) + 0.15 < float(gc_p[t, v]):
                    valid[t, u] = False
                else:
                    valid[t, v] = False
                stats["bone_outliers"] += 1

        # 3) Hard limb-steal gate (only when exclusive SAM masks are available).
        if other_masks is not None and img_h > 0 and img_w > 0:
            import cv2

            erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            for t in range(n_frames):
                if not pres_p[t]:
                    continue
                m_other_deep = (
                    cv2.erode(other_masks[t].astype(np.uint8), erode_k, iterations=1)
                    > 0
                )
                for k in range(n_joints):
                    if not valid[t, k]:
                        continue
                    kx = int(np.clip(round(float(kp_p[t, k, 0])), 0, img_w - 1))
                    ky = int(np.clip(round(float(kp_p[t, k, 1])), 0, img_h - 1))
                    if m_other_deep[ky, kx] and float(gc_p[t, k]) < mask_steal_conf_thr:
                        valid[t, k] = False
                        stats["mask_steal_outliers"] += 1

        # 4) Zero-Lag Confidence-Weighted Bidirectional RTS Kalman Smoother per joint,
        #    split on time gaps & whole-body track jumps and capped to <= max_bridge_s.
        for k in range(n_joints):
            for seg_s, seg_e in person_segments:
                subsegments = _split_bridgeable_subsegments(
                    seg_s,
                    seg_e,
                    valid[:, k],
                    timestamps_s=ts_arr,
                    median_dt=median_dt,
                    max_bridge_s=max_bridge_s,
                )
                for sub_s, sub_e, bridge_runs in subsegments:
                    sm_xy = _rts_smooth_continuous_segment(
                        obs=kp_p[sub_s:sub_e, k, :2].astype(np.float64),
                        conf=gc_p[sub_s:sub_e, k].astype(np.float64),
                        valid=valid[sub_s:sub_e, k],
                        dt_ratios=dt_ratios[sub_s:sub_e],
                        sigma=sigma,
                        q_acc=q_acc,
                    )
                    if clamp_max_x is not None and clamp_max_y is not None:
                        np.clip(sm_xy[:, 0], 0.0, clamp_max_x, out=sm_xy[:, 0])
                        np.clip(sm_xy[:, 1], 0.0, clamp_max_y, out=sm_xy[:, 1])

                    sub_pres = pres_p[sub_s:sub_e]
                    sub_val = valid[sub_s:sub_e, k]
                    write_val = sub_pres & sub_val
                    if np.any(write_val):
                        rel_v = np.flatnonzero(write_val)
                        kps_out[sub_s + rel_v, p, k, :2] = sm_xy[rel_v]

                    if bridge_runs:
                        for ga, gb in bridge_runs:
                            for t in range(ga, gb):
                                if not pres_p[t]:
                                    continue
                                xy = sm_xy[t - sub_s].copy()
                                if bp is not None and box_ok[t]:
                                    x1, y1, x2, y2 = bp[t]
                                    lo_x, hi_x = (x1, x2) if x1 <= x2 else (x2, x1)
                                    lo_y, hi_y = (y1, y2) if y1 <= y2 else (y2, y1)
                                    mx = float(bbox_margin_frac) * max(hi_x - lo_x, 0.0)
                                    my = float(bbox_margin_frac) * max(hi_y - lo_y, 0.0)
                                    xy[0] = float(np.clip(xy[0], lo_x - mx, hi_x + mx))
                                    xy[1] = float(np.clip(xy[1], lo_y - my, hi_y + my))
                                if clamp_max_x is not None and clamp_max_y is not None:
                                    xy[0] = float(np.clip(xy[0], 0.0, clamp_max_x))
                                    xy[1] = float(np.clip(xy[1], 0.0, clamp_max_y))
                                kps_out[t, p, k, :2] = xy
                                orig_c = float(kp_p[t, k, 2])
                                kps_out[t, p, k, 2] = (
                                    min(orig_c, bridged_conf_cap)
                                    if np.isfinite(orig_c)
                                    else 0.0
                                )

    if squeeze_person:
        return kps_out[:, 0], stats
    return kps_out, stats


def smooth_pose_table_rts(
    pose_df: pd.DataFrame,
    tracks_df: pd.DataFrame | None = None,
    *,
    bone_ratio_thresh: float = DEFAULT_BONE_RATIO_THRESH,
    vel_body_h_thresh: float = DEFAULT_VEL_BODY_H_THRESH,
    sigma: float = DEFAULT_RTS_SIGMA,
    q_acc: float = DEFAULT_RTS_Q_ACC,
    min_conf: float = DEFAULT_RTS_MIN_CONF,
    max_bridge_s: float = DEFAULT_RTS_MAX_BRIDGE_S,
    image_size: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply standalone bone-outlier gate + bidirectional RTS smoothing to a ``pose_3d`` table.

    Uses ``visibility_score`` for validity gating and Kalman weighting when
    present, else ``keypoint_confidence``. Splits smoothing on true time gaps
    (``timestamp_s`` when available, else ``frame_idx`` gaps ``> 1``), clamps
    smoothed coordinates to ``[0, W - 1] x [0, H - 1]`` when ``image_size`` is
    provided, and preserves all additive optional columns (``visibility_score``,
    ``vis_state``, ``raw_keypoint_confidence``, etc.).
    """
    if pose_df.empty:
        return pose_df.copy(), {
            "bone_outliers": 0,
            "vel_outliers": 0,
            "mask_steal_outliers": 0,
            "total_joint_frames": 0,
        }

    out = pose_df.copy()
    kp_index = {f"kp_{k:03d}": k for k in range(17)}
    f_col = out["frame_idx"].to_numpy(dtype=np.int64)
    t_col = out["track_id"].to_numpy(dtype=np.int64)
    k_mapped = out["keypoint_name"].map(kp_index).to_numpy()
    k_col = np.where(pd.isna(k_mapped), -1, k_mapped).astype(np.int64)
    xs = out["x_m"].to_numpy(dtype=np.float64, copy=True)
    ys = out["y_m"].to_numpy(dtype=np.float64, copy=True)
    cs = out["keypoint_confidence"].to_numpy(dtype=np.float64, copy=True)

    frame_ids, f_inv = np.unique(f_col, return_inverse=True)
    track_ids, t_inv = np.unique(t_col, return_inverse=True)
    n_frames, n_people = len(frame_ids), len(track_ids)

    kps = np.full((n_frames, n_people, 17, 3), np.nan, dtype=np.float32)
    present = np.zeros((n_frames, n_people), dtype=bool)
    boxes: np.ndarray | None = None

    has_vis = "visibility_score" in out.columns
    vis_scores: np.ndarray | None = (
        np.full((n_frames, n_people, 17), np.nan, dtype=np.float32) if has_vis else None
    )
    vs = (
        pd.to_numeric(out["visibility_score"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if has_vis
        else None
    )

    timestamps_s: np.ndarray | None = None
    if "timestamp_s" in out.columns:
        ts_col = pd.to_numeric(out["timestamp_s"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        ts_fin = np.isfinite(ts_col)
        if np.any(ts_fin):
            ts_by_frame = np.full(n_frames, np.nan, dtype=np.float64)
            # First finite timestamp per frame wins (matches original loop order).
            fin_idx = np.flatnonzero(ts_fin)
            f_fin = f_inv[fin_idx]
            uniq_ff, first_pos = np.unique(f_fin, return_index=True)
            ts_by_frame[uniq_ff] = ts_col[fin_idx[first_pos]]
            if np.isfinite(ts_by_frame).all():
                timestamps_s = ts_by_frame
    frame_indices = frame_ids.astype(np.int64, copy=False)

    valid_k = (k_col >= 0) & (k_col < 17)
    if np.any(valid_k):
        ti_v = f_inv[valid_k]
        pi_v = t_inv[valid_k]
        ki_v = k_col[valid_k]
        kps[ti_v, pi_v, ki_v, 0] = xs[valid_k]
        kps[ti_v, pi_v, ki_v, 1] = ys[valid_k]
        kps[ti_v, pi_v, ki_v, 2] = cs[valid_k]
        if vis_scores is not None and vs is not None:
            vis_scores[ti_v, pi_v, ki_v] = vs[valid_k]
        present[ti_v, pi_v] = True

    if tracks_df is not None and not tracks_df.empty:
        boxes = np.full((n_frames, n_people, 4), np.nan, dtype=np.float32)
        tr_f = tracks_df["frame_idx"].to_numpy(dtype=np.int64)
        tr_t = tracks_df["track_id"].to_numpy(dtype=np.int64)
        tr_b = tracks_df[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(
            dtype=np.float32
        )
        pos_f = np.searchsorted(frame_ids, tr_f)
        pos_t = np.searchsorted(track_ids, tr_t)
        ok_tr = (
            (pos_f < n_frames)
            & (pos_t < n_people)
            & (frame_ids[np.minimum(pos_f, n_frames - 1)] == tr_f)
            & (track_ids[np.minimum(pos_t, n_people - 1)] == tr_t)
        )
        if np.any(ok_tr):
            boxes[pos_f[ok_tr], pos_t[ok_tr]] = tr_b[ok_tr]

    smoothed, stats = rts_smooth_keypoints(
        kps,
        boxes=boxes,
        present=present,
        bone_ratio_thresh=bone_ratio_thresh,
        vel_body_h_thresh=vel_body_h_thresh,
        sigma=sigma,
        q_acc=q_acc,
        min_conf=min_conf,
        timestamps_s=timestamps_s,
        frame_indices=frame_indices,
        max_bridge_s=max_bridge_s,
        score_override=vis_scores,
        image_size=image_size,
    )

    if np.any(valid_k):
        ti_v = f_inv[valid_k]
        pi_v = t_inv[valid_k]
        ki_v = k_col[valid_k]
        xs[valid_k] = smoothed[ti_v, pi_v, ki_v, 0]
        ys[valid_k] = smoothed[ti_v, pi_v, ki_v, 1]
        cs[valid_k] = smoothed[ti_v, pi_v, ki_v, 2]

    out["x_m"] = xs
    out["y_m"] = ys
    out["keypoint_confidence"] = cs
    return out, stats


def _parse_image_size(raw: str | None) -> tuple[int, int] | None:
    """Parse ``WxH`` (or ``W,H``) image size string into ``(width, height)``."""
    if not raw:
        return None
    text = str(raw).strip().lower().replace(",", "x")
    parts = [p.strip() for p in text.split("x") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected --image-size WxH (e.g. 960x540), got {raw!r}.")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"--image-size dimensions must be positive, got {w}x{h}.")
    return (w, h)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``python -m video_inference.close_contact``."""
    parser = argparse.ArgumentParser(
        description=(
            "Apply bone-length/velocity outlier gating and zero-lag bidirectional "
            "RTS Kalman smoothing (opt-in close-contact pose post-processing)."
        )
    )
    parser.add_argument("--camera-dir", type=Path, required=True)
    parser.add_argument("--pose-input", default="pose_3d_refined.csv")
    parser.add_argument("--tracks-input", default="tracks_2d_filtered.csv")
    parser.add_argument("--pose-output", default="pose_3d_rts.csv")
    parser.add_argument("--summary-output", default="close_contact_rts_summary.json")
    parser.add_argument(
        "--bone-ratio-thresh", type=float, default=DEFAULT_BONE_RATIO_THRESH
    )
    parser.add_argument(
        "--vel-body-h-thresh", type=float, default=DEFAULT_VEL_BODY_H_THRESH
    )
    parser.add_argument("--sigma", type=float, default=DEFAULT_RTS_SIGMA)
    parser.add_argument("--q-acc", type=float, default=DEFAULT_RTS_Q_ACC)
    parser.add_argument("--min-conf", type=float, default=DEFAULT_RTS_MIN_CONF)
    parser.add_argument("--max-bridge-s", type=float, default=DEFAULT_RTS_MAX_BRIDGE_S)
    parser.add_argument(
        "--image-size",
        default=None,
        help="Optional frame size as WxH (e.g. 960x540); auto-probed from frames/ when omitted.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for opt-in close-contact bone-gated RTS Kalman smoothing."""
    from gaze_analysis.config import frame_image_size

    args = build_arg_parser().parse_args(argv)
    cam_dir: Path = args.camera_dir
    pose_df = pd.read_csv(cam_dir / args.pose_input)
    tracks_path = cam_dir / args.tracks_input
    tracks_df = pd.read_csv(tracks_path) if tracks_path.exists() else None
    resolved_size = _parse_image_size(args.image_size)
    if resolved_size is None and (cam_dir / "frames").is_dir():
        probed = frame_image_size(cam_dir, (0, 0))
        if probed != (0, 0):
            resolved_size = probed
    smoothed, stats = smooth_pose_table_rts(
        pose_df,
        tracks_df,
        bone_ratio_thresh=args.bone_ratio_thresh,
        vel_body_h_thresh=args.vel_body_h_thresh,
        sigma=args.sigma,
        q_acc=args.q_acc,
        min_conf=args.min_conf,
        max_bridge_s=args.max_bridge_s,
        image_size=resolved_size,
    )
    smoothed.to_csv(cam_dir / args.pose_output, index=False)
    (cam_dir / args.summary_output).write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(
        f"[close-contact-rts] {cam_dir.name}: "
        f"bone_outliers={stats['bone_outliers']}, "
        f"vel_outliers={stats['vel_outliers']} -> {args.pose_output}"
    )


if __name__ == "__main__":
    main()

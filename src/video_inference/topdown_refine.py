"""Refine parent/child keypoints with a top-down pose model (ViTPose).

The deployed pose model (a fine-tuned YOLO) finds people and keypoints in one
pass. Once identities are fixed, a heavier top-down model can re-estimate each
person's keypoints from their box. On past portal sessions ViTPose-plus
(Large or Huge) cut frame-to-frame keypoint jitter by ~24-38% versus the YOLO
keypoints (same frames, same people).

Top-down models have one failure mode that matters here: given the box of a
parent bending over a child, they can put the skeleton on the child. So the
refined skeleton is used only when it describes the same person as the YOLO
skeleton (keypoint similarity >= ``min_similarity``), and per keypoint only when
the refiner is confident. Keypoint confidences stay the YOLO values, because the
downstream interpolation and smoothing thresholds are calibrated to them.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from video_inference.offline_assoc import keypoint_similarity
from video_inference.visibility import (
    LOWER_BODY_KP_INDICES,
    compute_vitpose_vis,
)

# Large matches Huge on keypoint jitter (0.763 vs 0.766 of the YOLO jitter on
# 4 past cameras) at ~60% of the time; Base gives up much of the gain (0.905).
DEFAULT_REFINER = "usyd-community/vitpose-plus-large"
DEFAULT_CUES_OUTPUT = "intermediate/visibility_cues.npz"

# [(frame_idx, (n, 4) xyxy boxes), ...] -> per frame, one (17, 3) array
# (x, y, score) per box. Called with a batch of frames at a time.
Refiner = Callable[[list[tuple[int, np.ndarray]]], list[list[np.ndarray]]]

_LOWER_BODY_MASK = np.zeros(17, dtype=bool)
_LOWER_BODY_MASK[list(LOWER_BODY_KP_INDICES)] = True
_LR_UPPER_PAIRS: tuple[tuple[int, int], ...] = ((5, 6), (7, 8), (9, 10))
_LR_LOWER_PAIRS: tuple[tuple[int, int], ...] = ((13, 14), (15, 16))
_LR_SWAP_PAIRS: tuple[tuple[int, int], ...] = (
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
)
_HEATMAP_STAT_KEYS: tuple[str, ...] = (
    "vit_peak",
    "hess_curv",
    "mass_5x5",
    "second_peak_ratio",
    "entropy_relu",
    "hm_border_dist",
)
_NORM_CACHE: dict[str, tuple[Any, Any]] = {}


def _unswap_lr_body(
    student: np.ndarray,
    refined: np.ndarray,
    vis: np.ndarray | None,
    min_refined_score: float,
    min_student_score: float = 0.30,
    pairs: tuple[tuple[int, int], ...] = _LR_SWAP_PAIRS,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Un-swap L/R refined limb pairs if swapping cuts distance to student > 25%."""
    ref = refined.copy()
    vis_out = vis.copy() if vis is not None else None
    for l_idx, r_idx in pairs:
        if (
            student[l_idx, 2] < min_student_score
            or student[r_idx, 2] < min_student_score
            or ref[l_idx, 2] < min_refined_score
            or ref[r_idx, 2] < min_refined_score
        ):
            continue
        if not (
            np.isfinite(student[l_idx, :2]).all()
            and np.isfinite(student[r_idx, :2]).all()
            and np.isfinite(ref[l_idx, :2]).all()
            and np.isfinite(ref[r_idx, :2]).all()
        ):
            continue
        d_orig = float(
            np.hypot(*(ref[l_idx, :2] - student[l_idx, :2]))
            + np.hypot(*(ref[r_idx, :2] - student[r_idx, :2]))
        )
        d_swap = float(
            np.hypot(*(ref[l_idx, :2] - student[r_idx, :2]))
            + np.hypot(*(ref[r_idx, :2] - student[l_idx, :2]))
        )
        if d_orig > 1e-6 and d_swap < 0.75 * d_orig:
            ref[[l_idx, r_idx]] = ref[[r_idx, l_idx]]
            if vis_out is not None:
                vis_out[[l_idx, r_idx]] = vis_out[[r_idx, l_idx]]
    return ref, vis_out


def _unswap_lr_lower_body(
    student: np.ndarray,
    refined: np.ndarray,
    vis: np.ndarray | None,
    min_refined_score: float,
    min_student_score: float = 0.30,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Un-swap L/R refined knees or ankles if swapping cuts distance to student > 25%."""
    return _unswap_lr_body(
        student,
        refined,
        vis,
        min_refined_score=min_refined_score,
        min_student_score=min_student_score,
        pairs=_LR_LOWER_PAIRS,
    )


def fuse_person_keypoints(
    student: np.ndarray,
    refined: np.ndarray,
    box_height: float,
    min_similarity: float = 0.5,
    min_refined_score: float = 0.3,
    box_width: float | None = None,
    box_xyxy: Sequence[float] | np.ndarray | None = None,
    max_oob_margin_frac: float = 0.15,
    lower_body_oob_margin_frac: float = 0.04,
    image_size: tuple[int, int] | None = None,
    vit_vis: np.ndarray | None = None,
    min_lower_student_score: float = 0.25,
    strong_lower_vit_vis: float = 0.65,
    lower_jump_frac: float = 0.35,
    upper_jump_frac: float = 0.35,
    min_upper_student_score: float = 0.25,
    blend_band: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """Combine one person's YOLO and top-down keypoints.

    Args:
        student: (17, 3) YOLO keypoints (x, y, conf).
        refined: (17, 3) top-down keypoints (x, y, score).
        box_height: Person box height in pixels.
        min_similarity: Below this the refiner is assumed to have locked onto
            someone else, and the YOLO keypoints are kept unchanged.
        min_refined_score: Refined positions are used only for keypoints the
            refiner scores at least this high.
        box_width: Optional person box width in pixels. When supplied, OKS
            scale uses ``sqrt(box_width * box_height)`` (standard COCO area
            scale) instead of ``0.7 * box_height``.
        box_xyxy: Optional person bounding box ``[x1, y1, x2, y2]`` in pixels.
            When supplied, refined joints outside the allowed box margin fall
            back to the YOLO keypoint.
        max_oob_margin_frac: Allowed out-of-box margin as a fraction of
            ``max(box_w, box_h)`` for upper-body joints (``kp_0..10``).
        lower_body_oob_margin_frac: Tighter out-of-box margin fraction for
            lower-body joints (``kp_11..16``, default ``0.04``).
        image_size: Optional frame ``(width, height)`` in pixels; enforces a
            hard ``[0, W) x [0, H)`` image-bounds check on refined joints.
        vit_vis: Optional ``(17,)`` calibrated ViTPose visibility scores in
            ``[0, 1]`` (defaults to ``clip(refined[:, 2], 0, 1)``).
        min_lower_student_score: Student confidence required for lower-body
            fusion unless ``vit_vis >= strong_lower_vit_vis`` strictly inside
            ``box_xyxy``.
        strong_lower_vit_vis: Calibrated ViTPose visibility floor allowing a
            strictly-in-box lower-body joint to refine a low-confidence student.
        lower_jump_frac: Maximum allowed ``||refined - student|| / max(bw, bh)``
            for lower-body joints when student confidence is at least
            ``min_lower_student_score``.
        upper_jump_frac: Maximum allowed ``||refined - student|| / max(bw, bh)``
            for upper-body joints (``kp_0..10``) when student confidence is at
            least ``min_upper_student_score``.
        min_upper_student_score: Student confidence floor above which the
            upper-body jump guard rejects wild ViTPose snaps.
        blend_band: Score width above ``min_refined_score`` over which
            coordinates blend smoothly from student to refined (eliminating
            hard toggle snaps near threshold).

    Returns:
        ``(keypoints, used_refined)``; confidences are always the YOLO ones.
    """
    stu = np.asarray(student, dtype=float)
    ref_in = np.asarray(refined, dtype=float)
    if box_width is not None and box_width > 0 and box_height > 0:
        scale = float(np.sqrt(max(box_width * box_height, 1.0)))
    else:
        scale = 0.7 * box_height
    sim = keypoint_similarity(stu, ref_in, scale=scale)
    if np.isnan(sim) or sim < min_similarity:
        return stu.copy(), False

    vis_in = (
        np.clip(np.asarray(vit_vis, dtype=float), 0.0, 1.0)
        if vit_vis is not None
        else np.clip(ref_in[:, 2], 0.0, 1.0)
    )
    vis_in = np.where(np.isfinite(vis_in), vis_in, 0.0)
    ref, vis_arr = _unswap_lr_body(
        stu, ref_in, vis_in, min_refined_score=min_refined_score
    )
    assert vis_arr is not None

    fused = stu.copy()
    take = (
        (ref[:, 2] >= min_refined_score)
        & np.isfinite(ref[:, 0])
        & np.isfinite(ref[:, 1])
    )

    if image_size is not None:
        img_w, img_h = float(image_size[0]), float(image_size[1])
        if img_w > 0.0 and img_h > 0.0:
            in_image = (
                (ref[:, 0] >= 0.0)
                & (ref[:, 0] < img_w)
                & (ref[:, 1] >= 0.0)
                & (ref[:, 1] < img_h)
            )
            take = take & in_image

    if box_xyxy is not None:
        x1, y1, x2, y2 = (float(box_xyxy[i]) for i in range(4))
        bw = max(x2 - x1, 0.0)
        bh = max(y2 - y1, 0.0)
        box_scale = max(bw, bh, 1.0)
        upper_m = max(0.0, float(max_oob_margin_frac))
        lower_m = min(upper_m, max(0.0, float(lower_body_oob_margin_frac)))
        margins = np.where(_LOWER_BODY_MASK, lower_m, upper_m) * max(bw, bh)
        in_bounds = (
            (ref[:, 0] >= x1 - margins)
            & (ref[:, 0] <= x2 + margins)
            & (ref[:, 1] >= y1 - margins)
            & (ref[:, 1] <= y2 + margins)
        )
        take = take & in_bounds
        strictly_in_box = (
            (ref[:, 0] >= x1)
            & (ref[:, 0] <= x2)
            & (ref[:, 1] >= y1)
            & (ref[:, 1] <= y2)
        )
    else:
        bw_est = (
            float(box_width)
            if (box_width is not None and box_width > 0)
            else 0.5 * max(float(box_height), 1.0)
        )
        box_scale = max(bw_est, float(box_height), 1.0)
        strictly_in_box = np.ones(17, dtype=bool)

    # Prevent whole-skeleton OKS >= 0.5 from smuggling occluded lower limbs.
    student_lower_ok = stu[:, 2] >= float(min_lower_student_score)
    strong_vit_ok = (vis_arr >= float(strong_lower_vit_vis)) & strictly_in_box
    lower_allow = student_lower_ok | strong_vit_ok

    # Reject wild ViTPose snaps on both upper and lower body when student is confident.
    student_upper_ok = stu[:, 2] >= float(min_upper_student_score)
    student_conf_ok = np.where(_LOWER_BODY_MASK, student_lower_ok, student_upper_ok)
    stu_finite = np.isfinite(stu[:, 0]) & np.isfinite(stu[:, 1])
    dist_yv = np.where(
        stu_finite & np.isfinite(ref[:, 0]) & np.isfinite(ref[:, 1]),
        np.hypot(ref[:, 0] - stu[:, 0], ref[:, 1] - stu[:, 1]),
        0.0,
    )
    lower_lim = float(lower_jump_frac)
    upper_lim = float(upper_jump_frac)
    jump_enabled = np.where(_LOWER_BODY_MASK, lower_lim > 0.0, upper_lim > 0.0)
    jump_limit = np.where(_LOWER_BODY_MASK, lower_lim, upper_lim) * box_scale
    jump_ok = (
        (~jump_enabled) | (~student_conf_ok) | (~stu_finite) | (dist_yv <= jump_limit)
    )
    take = take & jump_ok & ((~_LOWER_BODY_MASK) | lower_allow)

    if not np.any(take):
        return stu.copy(), False

    # Smooth linear blending over [min_refined_score, min_refined_score + blend_band].
    alpha = np.zeros(17, dtype=float)
    if blend_band > 0.0:
        alpha[take] = np.clip(
            (ref[take, 2] - float(min_refined_score)) / float(blend_band), 0.0, 1.0
        )
    else:
        alpha[take] = 1.0
    stu_bad = take & (~stu_finite)
    alpha[stu_bad] = 1.0

    active = alpha > 0.0
    if not np.any(active):
        return stu.copy(), False
    a = alpha[active, None]
    fused[active, :2] = np.where(
        stu_bad[active, None],
        ref[active, :2],
        (1.0 - a) * stu[active, :2] + a * ref[active, :2],
    )
    return fused, True


def save_visibility_cues(path: Path, cues: dict[str, Any]) -> Path:
    """Save compact per-person-frame ViTPose heatmap & disagreement cues."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "frame_idx": np.asarray(cues["frame_idx"], dtype=np.int32),
        "track_id": np.asarray(cues["track_id"], dtype=np.int32),
        "used_refined": np.asarray(cues["used_refined"], dtype=bool),
        "d_yv": np.asarray(cues["d_yv"], dtype=np.float32),
        "image_size": np.asarray(cues.get("image_size", (0, 0)), dtype=np.int32),
    }
    for key in _HEATMAP_STAT_KEYS:
        if key in cues:
            payload[key] = np.asarray(cues[key], dtype=np.float32)
    np.savez_compressed(path, **payload)
    return path


def load_visibility_cues(path: Path) -> dict[str, Any]:
    """Load a visibility cues ``.npz`` written by :func:`save_visibility_cues`."""
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def refine_pose_table(
    tracks: pd.DataFrame,
    pose: pd.DataFrame,
    refiner: Refiner,
    batch_frames: int = 32,
    *,
    image_size: tuple[int, int] | None = None,
    cues_output_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Refine every person-frame in a ``pose_3d`` table.

    Args:
        tracks: ``tracks_2d`` table (one row per person per frame).
        pose: Matching ``pose_3d`` table (17 rows per person per frame).
        refiner: Callable returning top-down keypoints for a batch of frames.
        batch_frames: Frames per refiner call (default 32).
        image_size: Optional frame ``(width, height)`` in pixels for hard OOB check.
        cues_output_path: Optional path to persist ``visibility_cues.npz`` sidecar.

    Returns:
        ``(refined_pose, summary)``. The refined table has the same columns
        and rows as ``pose``.
    """
    kp_index = {f"kp_{k:03d}": k for k in range(17)}
    if pose.empty:
        pose_out = pose.copy()
        xy = np.zeros((0, 3), dtype=float)
        starts: dict[tuple[int, int], int] = {}
    else:
        f_pose = pose["frame_idx"].to_numpy(dtype=np.int64)
        t_pose = pose["track_id"].to_numpy(dtype=np.int64)
        k_mapped = pose["keypoint_name"].map(kp_index).to_numpy()
        k_pose = np.where(pd.isna(k_mapped), -1, k_mapped).astype(np.int64)
        order = np.lexsort((k_pose, t_pose, f_pose))
        pose_out = pose.iloc[order].reset_index(drop=True)
        f_pose = f_pose[order]
        t_pose = t_pose[order]
        k_pose = k_pose[order]
        # copy=True: pandas 3 (copy-on-write) can return a read-only view, and the
        # refined keypoints are written into this array.
        xy = pose_out[["x_m", "y_m", "keypoint_confidence"]].to_numpy(
            dtype=float, copy=True
        )
        n_pose = len(f_pose)
        starts = {}
        kp_seq = np.arange(17, dtype=np.int64)
        if n_pose >= 17 and n_pose % 17 == 0:
            f_blk = f_pose.reshape(-1, 17)
            t_blk = t_pose.reshape(-1, 17)
            k_blk = k_pose.reshape(-1, 17)
            ok_blk = (
                np.all(f_blk == f_blk[:, :1], axis=1)
                & np.all(t_blk == t_blk[:, :1], axis=1)
                & np.all(k_blk == kp_seq[None, :], axis=1)
            )
            if bool(np.all(ok_blk)):
                starts = {
                    (int(f_val), int(t_val)): b_i * 17
                    for b_i, (f_val, t_val) in enumerate(
                        zip(f_blk[:, 0].tolist(), t_blk[:, 0].tolist())
                    )
                }
        if not starts and n_pose >= 17:
            cand = np.flatnonzero(k_pose == 0)
            cand = cand[cand + 17 <= n_pose]
            for i in cand.tolist():
                if (
                    np.all(f_pose[i : i + 17] == f_pose[i])
                    and np.all(t_pose[i : i + 17] == t_pose[i])
                    and np.array_equal(k_pose[i : i + 17], kp_seq)
                ):
                    starts[(int(f_pose[i]), int(t_pose[i]))] = i

    refined_count = person_count = 0
    cue_frames: list[int] = []
    cue_tracks: list[int] = []
    cue_used: list[bool] = []
    cue_dyv: list[np.ndarray] = []
    cue_stats: dict[str, list[np.ndarray]] = {k: [] for k in _HEATMAP_STAT_KEYS}
    resolved_img_size: tuple[int, int] | None = image_size

    if tracks.empty:
        per_frame: list[tuple[int, np.ndarray, np.ndarray]] = []
    else:
        tf = tracks["frame_idx"].to_numpy(dtype=np.int64)
        tt = tracks["track_id"].to_numpy(dtype=np.int64)
        tb = tracks[["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(dtype=float)
        t_order = np.argsort(tf, kind="mergesort")
        tf_s = tf[t_order]
        tt_s = tt[t_order]
        tb_s = tb[t_order]
        uniq_f, split_idx = np.unique(tf_s, return_index=True)
        tt_groups = np.split(tt_s, split_idx[1:])
        tb_groups = np.split(tb_s, split_idx[1:])
        per_frame = [
            (int(f_val), t_grp, b_grp)
            for f_val, t_grp, b_grp in zip(uniq_f.tolist(), tt_groups, tb_groups)
        ]

    step = max(1, int(batch_frames))
    batches = [per_frame[b : b + step] for b in range(0, len(per_frame), step)]
    submit_prep = getattr(refiner, "submit_prepare", None)
    run_prep = getattr(refiner, "run_prepared", None)
    use_prefetch = callable(submit_prep) and callable(run_prep) and len(batches) > 1
    pending_future = (
        submit_prep([(f, boxes) for f, _, boxes in batches[0]])
        if use_prefetch
        else None
    )

    for b_idx, batch in enumerate(batches):
        if use_prefetch:
            cur_future = pending_future
            if b_idx + 1 < len(batches):
                pending_future = submit_prep(
                    [(f, boxes) for f, _, boxes in batches[b_idx + 1]]
                )
            else:
                pending_future = None
            results = run_prep(cur_future)
        else:
            results = refiner([(f, boxes) for f, _, boxes in batch])
        batch_stats = getattr(refiner, "last_batch_stats", None)
        refiner_img_size = getattr(refiner, "last_image_size", None)
        if resolved_img_size is None and refiner_img_size is not None:
            resolved_img_size = (int(refiner_img_size[0]), int(refiner_img_size[1]))

        for frame_pos, ((frame_idx, track_ids, boxes), refs) in enumerate(
            zip(batch, results)
        ):
            frame_stat_list = (
                batch_stats[frame_pos]
                if (batch_stats is not None and frame_pos < len(batch_stats))
                else None
            )
            for p_pos, (track_id, box, ref) in enumerate(zip(track_ids, boxes, refs)):
                start = starts.get((frame_idx, int(track_id)))
                if start is None:
                    continue
                person_count += 1
                student_kps = xy[start : start + 17].copy()
                ref_arr = np.asarray(ref, dtype=float)
                p_stats = (
                    frame_stat_list[p_pos]
                    if (frame_stat_list is not None and p_pos < len(frame_stat_list))
                    else None
                )
                vit_vis = (
                    compute_vitpose_vis(ref_arr[:, 2], p_stats)
                    if p_stats is not None
                    else None
                )
                fused, used = fuse_person_keypoints(
                    student_kps,
                    ref_arr,
                    box_height=float(box[3] - box[1]),
                    box_width=float(box[2] - box[0]),
                    box_xyxy=box,
                    image_size=resolved_img_size,
                    vit_vis=vit_vis,
                )
                if used:
                    xy[start : start + 17] = fused
                    refined_count += 1

                if cues_output_path is not None:
                    cue_frames.append(int(frame_idx))
                    cue_tracks.append(int(track_id))
                    cue_used.append(bool(used))
                    both_fin = (
                        np.isfinite(student_kps[:, 0])
                        & np.isfinite(student_kps[:, 1])
                        & np.isfinite(ref_arr[:, 0])
                        & np.isfinite(ref_arr[:, 1])
                    )
                    dyv = np.where(
                        both_fin,
                        np.hypot(
                            student_kps[:, 0] - ref_arr[:, 0],
                            student_kps[:, 1] - ref_arr[:, 1],
                        ),
                        np.nan,
                    ).astype(np.float32)
                    cue_dyv.append(dyv)
                    for key in _HEATMAP_STAT_KEYS:
                        if p_stats is not None and key in p_stats:
                            cue_stats[key].append(
                                np.asarray(p_stats[key], dtype=np.float32)
                            )
                        elif key == "vit_peak":
                            cue_stats[key].append(ref_arr[:, 2].astype(np.float32))
                        else:
                            cue_stats[key].append(np.full(17, np.nan, dtype=np.float32))

    if not pose_out.empty:
        pose_out[["x_m", "y_m", "keypoint_confidence"]] = xy
    summary: dict[str, Any] = {
        "persons": person_count,
        "persons_refined": refined_count,
        "share_refined": refined_count / person_count if person_count else 0.0,
    }
    if cues_output_path is not None:
        cues_payload: dict[str, Any] = {
            "frame_idx": np.asarray(cue_frames, dtype=np.int32),
            "track_id": np.asarray(cue_tracks, dtype=np.int32),
            "used_refined": np.asarray(cue_used, dtype=bool),
            "d_yv": (
                np.stack(cue_dyv, axis=0)
                if cue_dyv
                else np.zeros((0, 17), dtype=np.float32)
            ),
            "image_size": np.asarray(
                resolved_img_size if resolved_img_size is not None else (0, 0),
                dtype=np.int32,
            ),
        }
        for key in _HEATMAP_STAT_KEYS:
            cues_payload[key] = (
                np.stack(cue_stats[key], axis=0)
                if cue_stats[key]
                else np.zeros((0, 17), dtype=np.float32)
            )
        save_visibility_cues(Path(cues_output_path), cues_payload)
        summary["cues_output"] = str(cues_output_path)
    return pose_out, summary


# ViTPose input and heatmap geometry (COCO top-down): crops are 192x256 and
# heatmaps 48x64. The math below mirrors transformers' VitPoseImageProcessor
# (box_to_center_and_scale, get_warp_matrix, DARK decoding, transform_preds),
# but crops with OpenCV and decodes on the GPU: the reference implementation
# warps each crop with scipy and decodes heatmaps on the CPU, which took ~2/3
# of the refinement time.
_IN_W, _IN_H = 192, 256
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _center_scale(boxes_xyxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Box -> (center, scale/200) with the 192:256 aspect and 1.25 padding."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    raw_w = boxes[:, 2] - boxes[:, 0]
    raw_h = boxes[:, 3] - boxes[:, 1]
    center = np.stack([boxes[:, 0] + raw_w * 0.5, boxes[:, 1] + raw_h * 0.5], axis=1)
    w = np.maximum(raw_w, 1.0)
    h = np.maximum(raw_h, 1.0)
    aspect = _IN_W / _IN_H
    h = np.where(w > aspect * h, w / aspect, h)
    w = np.where(w < aspect * h, h * aspect, w)
    scale = np.stack([w, h], axis=1) / 200.0 * 1.25
    return center.astype(np.float32), scale.astype(np.float32)


def crop_people(image_rgb: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
    """Affine-crop each person box to a 192x256 RGB patch (uint8, NHWC)."""
    import cv2

    centers, scales = _center_scale(boxes_xyxy)
    crops = np.zeros((len(centers), _IN_H, _IN_W, 3), dtype=np.uint8)
    out_w, out_h = _IN_W - 1.0, _IN_H - 1.0
    for i, (center, scale) in enumerate(zip(centers, scales)):
        roi_w, roi_h = scale * 200.0
        sx, sy = out_w / roi_w, out_h / roi_h
        matrix = np.array(
            [
                [sx, 0.0, sx * (-center[0] + 0.5 * roi_w)],
                [0.0, sy, sy * (-center[1] + 0.5 * roi_h)],
            ],
            dtype=np.float32,
        )
        crops[i] = cv2.warpAffine(
            image_rgb,
            matrix,
            (_IN_W, _IN_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return crops


def normalize_crops(crops_nhwc: Any, device: str, dtype: Any) -> Any:
    """uint8 NHWC crops -> ImageNet-normalized NCHW tensor on ``device``."""
    import torch

    dev_key = str(device)
    cached = _NORM_CACHE.get(dev_key)
    if cached is None:
        mean = torch.tensor(_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        _NORM_CACHE[dev_key] = (mean, std)
    else:
        mean, std = cached

    x = (
        crops_nhwc.to(device=device, non_blocking=True).permute(0, 3, 1, 2).float()
        / 255.0
    )
    return ((x - mean) / std).to(dtype)


def _gaussian_blur_like_scipy(
    heatmaps: Any, sigma: float = 0.8, radius: int = 5
) -> Any:
    """Separable Gaussian blur matching scipy.ndimage.gaussian_filter (mode='reflect')."""
    import torch
    from torch.nn import functional

    offsets = torch.arange(
        -radius, radius + 1, device=heatmaps.device, dtype=heatmaps.dtype
    )
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    n, k, h, w = heatmaps.shape
    x = heatmaps.reshape(n * k, 1, h, w)
    # scipy 'reflect' mirrors including the edge sample (d c b a | a b c d).
    x = torch.cat([x[..., :radius].flip(-1), x, x[..., -radius:].flip(-1)], dim=-1)
    x = functional.conv2d(x, kernel.view(1, 1, 1, -1))
    x = torch.cat(
        [x[..., :radius, :].flip(-2), x, x[..., -radius:, :].flip(-2)], dim=-2
    )
    x = functional.conv2d(x, kernel.view(1, 1, -1, 1))
    return x.reshape(n, k, h, w)


def _decode_heatmaps_numpy(
    heatmaps: np.ndarray,
    boxes_xyxy: np.ndarray,
    *,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Pure-NumPy/SciPy DARK decoder and heatmap uncertainty extractor."""
    from scipy.ndimage import maximum_filter

    heat = np.asarray(heatmaps, dtype=np.float32)
    n, k, h, w = heat.shape
    flat = heat.reshape(n, k, -1)
    idx = np.argmax(flat, axis=-1)
    scores = np.take_along_axis(flat, idx[..., None], axis=-1).squeeze(-1)
    px0 = idx % w
    py0 = idx // w
    x = px0.astype(np.float32)
    y = py0.astype(np.float32)

    # Separable Gaussian blur matching _gaussian_blur_like_scipy (mode='reflect')
    radius = 5
    sigma = 0.8
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    blurred = np.empty_like(heat)
    for ni in range(n):
        for ki in range(k):
            img = heat[ni, ki]
            pad_x = np.concatenate(
                [img[:, :radius][:, ::-1], img, img[:, -radius:][:, ::-1]], axis=1
            )
            tmp = np.zeros_like(img)
            for j, kv in enumerate(kernel):
                tmp += kv * pad_x[:, j : j + w]
            pad_y = np.concatenate(
                [tmp[:radius, :][::-1, :], tmp, tmp[-radius:, :][::-1, :]], axis=0
            )
            out_img = np.zeros_like(img)
            for j, kv in enumerate(kernel):
                out_img += kv * pad_y[j : j + h, :]
            blurred[ni, ki] = out_img

    log_heat = np.log(np.clip(blurred, 0.001, 50.0))
    padded = np.pad(log_heat, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    px = px0 + 1
    py = py0 + 1
    n_idx = np.arange(n)[:, None]
    k_idx = np.arange(k)[None, :]

    def at(dx: int, dy: int) -> np.ndarray:
        return padded[n_idx, k_idx, py + dy, px + dx]

    c = at(0, 0)
    gx = 0.5 * (at(1, 0) - at(-1, 0))
    gy = 0.5 * (at(0, 1) - at(0, -1))
    hxx = at(1, 0) - 2.0 * c + at(-1, 0)
    hyy = at(0, 1) - 2.0 * c + at(0, -1)
    hxy = 0.5 * (
        at(1, 1) - at(1, 0) - at(0, 1) + 2.0 * c - at(-1, 0) - at(0, -1) + at(-1, -1)
    )
    eps = float(np.finfo(np.float32).eps)
    hxx_e, hyy_e = hxx + eps, hyy + eps
    det = hxx_e * hyy_e - hxy * hxy
    valid = np.abs(det) > 1e-12
    safe_det = np.where(valid, det, 1.0)
    inv_xx, inv_yy, inv_xy = hyy_e / safe_det, hxx_e / safe_det, -hxy / safe_det
    step_x = np.clip(np.where(valid, inv_xx * gx + inv_xy * gy, 0.0), -1.0, 1.0)
    step_y = np.clip(np.where(valid, inv_xy * gx + inv_yy * gy, 0.0), -1.0, 1.0)
    x = x - step_x
    y = y - step_y

    centers, scales = _center_scale(boxes_xyxy)
    roi = scales * 200.0
    img_x = x * (roi[:, :1] / (w - 1.0)) + centers[:, :1] - roi[:, :1] * 0.5
    img_y = y * (roi[:, 1:] / (h - 1.0)) + centers[:, 1:] - roi[:, 1:] * 0.5
    keypoints = np.stack([img_x, img_y, scores], axis=-1).astype(np.float32)
    if not return_stats:
        return keypoints

    pos = np.maximum(heat, 0.0)
    pos_flat = pos.reshape(n, k, -1)
    total_mass = pos_flat.sum(axis=-1)
    safe_mass = np.maximum(total_mass, 1e-8)

    # 5x5 local mass concentration
    mass_5x5 = np.zeros((n, k), dtype=np.float32)
    for ni in range(n):
        for ki in range(k):
            if total_mass[ni, ki] <= 1e-8:
                continue
            y0, y1 = max(0, int(py0[ni, ki]) - 2), min(h, int(py0[ni, ki]) + 3)
            x0, x1 = max(0, int(px0[ni, ki]) - 2), min(w, int(px0[ni, ki]) + 3)
            mass_5x5[ni, ki] = float(
                np.clip(pos[ni, ki, y0:y1, x0:x1].sum() / safe_mass[ni, ki], 0.0, 1.0)
            )

    # 2nd local peak / 1st peak outside 5x5 neighborhood
    local_max = maximum_filter(pos, size=(1, 1, 3, 3), mode="constant", cval=0.0)
    is_lmax = (pos == local_max) & (pos > 0.0)
    yy = np.arange(h).reshape(1, 1, h, 1)
    xx = np.arange(w).reshape(1, 1, 1, w)
    in_5x5 = (np.abs(yy - py0[:, :, None, None]) <= 2) & (
        np.abs(xx - px0[:, :, None, None]) <= 2
    )
    outside_peaks = np.where(is_lmax & (~in_5x5), pos, 0.0)
    second_peak = outside_peaks.reshape(n, k, -1).max(axis=-1)
    second_peak_ratio = np.where(
        scores > 1e-8,
        np.clip(second_peak / np.maximum(scores, 1e-8), 0.0, 1.0),
        1.0,
    ).astype(np.float32)

    # Normalized spatial Shannon entropy over rectified heatmap
    probs = pos_flat / safe_mass[..., None]
    ent = -(probs * np.log(np.maximum(probs, 1e-12))).sum(axis=-1) / math.log(
        max(h * w, 2)
    )
    entropy_relu = np.where(total_mass > 1e-8, np.clip(ent, 0.0, 1.0), 1.0).astype(
        np.float32
    )

    hess_curv = np.maximum(-0.5 * (hxx + hyy), 0.0).astype(np.float32)
    hm_border_dist = np.minimum(
        np.minimum(px0, (w - 1) - px0), np.minimum(py0, (h - 1) - py0)
    ).astype(np.float32)

    stats = {
        "vit_peak": scores.astype(np.float32),
        "hess_curv": hess_curv,
        "mass_5x5": mass_5x5,
        "second_peak_ratio": second_peak_ratio,
        "entropy_relu": entropy_relu,
        "hm_border_dist": hm_border_dist,
    }
    return keypoints, stats


def decode_heatmaps(
    heatmaps: Any,
    boxes_xyxy: np.ndarray,
    *,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Heatmaps (N, 17, 64, 48) -> image keypoints (N, 17, 3) as (x, y, score).

    Argmax plus DARK sub-pixel refinement (log-heatmap Taylor expansion), then
    the unbiased mapping back to image coordinates, all on the heatmaps' device.
    When ``return_stats=True``, also returns a dict of ``(N, 17)`` heatmap
    uncertainty metrics (``vit_peak``, ``hess_curv``, ``mass_5x5``,
    ``second_peak_ratio``, ``entropy_relu``, ``hm_border_dist``) at ~0 extra
    cost on the heatmaps' device.
    """
    if isinstance(heatmaps, np.ndarray):
        return _decode_heatmaps_numpy(heatmaps, boxes_xyxy, return_stats=return_stats)

    import torch
    from torch.nn import functional

    heat = heatmaps.float()
    n, k, h, w = heat.shape
    flat = heat.reshape(n, k, -1)
    scores, idx = flat.max(dim=-1)
    px0 = idx % w
    py0 = torch.div(idx, w, rounding_mode="floor")
    x = px0.float()
    y = py0.float()
    log_heat = torch.log(_gaussian_blur_like_scipy(heat).clamp(0.001, 50.0))
    padded = functional.pad(
        log_heat.reshape(n * k, 1, h, w), (1, 1, 1, 1), mode="replicate"
    )
    padded = padded.reshape(n, k, h + 2, w + 2)
    px = px0 + 1
    py = py0 + 1

    def at(dx: int, dy: int) -> Any:
        flat_idx = (py + dy) * (w + 2) + (px + dx)
        return padded.reshape(n, k, -1).gather(-1, flat_idx.unsqueeze(-1)).squeeze(-1)

    c = at(0, 0)
    gx = 0.5 * (at(1, 0) - at(-1, 0))
    gy = 0.5 * (at(0, 1) - at(0, -1))
    hxx = at(1, 0) - 2 * c + at(-1, 0)
    hyy = at(0, 1) - 2 * c + at(0, -1)
    hxy = 0.5 * (
        at(1, 1) - at(1, 0) - at(0, 1) + 2 * c - at(-1, 0) - at(0, -1) + at(-1, -1)
    )
    eps = float(np.finfo(np.float32).eps)
    hxx_e, hyy_e = hxx + eps, hyy + eps
    det = hxx_e * hyy_e - hxy * hxy
    valid = det.abs() > 1e-12
    safe_det = torch.where(valid, det, torch.ones_like(det))
    inv_xx, inv_yy, inv_xy = hyy_e / safe_det, hxx_e / safe_det, -hxy / safe_det
    step_x = torch.where(valid, inv_xx * gx + inv_xy * gy, torch.zeros_like(gx)).clamp(
        -1.0, 1.0
    )
    step_y = torch.where(valid, inv_xy * gx + inv_yy * gy, torch.zeros_like(gy)).clamp(
        -1.0, 1.0
    )
    x = x - step_x
    y = y - step_y

    centers, scales = _center_scale(boxes_xyxy)
    centers_t = torch.from_numpy(centers).to(heat.device)
    roi = torch.from_numpy(scales * 200.0).to(heat.device)
    img_x = x * (roi[:, :1] / (w - 1.0)) + centers_t[:, :1] - roi[:, :1] * 0.5
    img_y = y * (roi[:, 1:] / (h - 1.0)) + centers_t[:, 1:] - roi[:, 1:] * 0.5
    if not return_stats:
        return torch.stack([img_x, img_y, scores], dim=-1).cpu().numpy()

    pos = heat.clamp(min=0.0)
    pos_flat = pos.reshape(n, k, -1)
    total_mass = pos_flat.sum(dim=-1)
    safe_mass = total_mass.clamp(min=1e-8)

    # 5x5 mass concentration around peak (single GPU avg_pool2d kernel)
    sum_5x5 = (
        functional.avg_pool2d(
            pos.reshape(n * k, 1, h, w),
            kernel_size=5,
            stride=1,
            padding=2,
            divisor_override=1,
        )
        .reshape(n, k, -1)
        .gather(-1, idx.unsqueeze(-1))
        .squeeze(-1)
    )
    mass_5x5 = torch.where(
        total_mass > 1e-8,
        (sum_5x5 / safe_mass).clamp(0.0, 1.0),
        torch.zeros_like(scores),
    )

    # 2nd local peak / 1st peak outside 5x5 around (px0, py0)
    local_max = functional.max_pool2d(
        pos.reshape(n * k, 1, h, w), kernel_size=3, stride=1, padding=1
    ).reshape(n, k, h, w)
    is_lmax = (pos == local_max) & (pos > 0.0)
    yy = torch.arange(h, device=heat.device).view(1, 1, h, 1)
    xx = torch.arange(w, device=heat.device).view(1, 1, 1, w)
    in_5x5 = ((yy - py0.unsqueeze(-1).unsqueeze(-1)).abs() <= 2) & (
        (xx - px0.unsqueeze(-1).unsqueeze(-1)).abs() <= 2
    )
    outside = pos.masked_fill(~(is_lmax & ~in_5x5), 0.0)
    second_peak = outside.reshape(n, k, -1).max(dim=-1).values
    second_peak_ratio = torch.where(
        scores > 1e-8,
        (second_peak / scores.clamp(min=1e-8)).clamp(0.0, 1.0),
        torch.ones_like(scores),
    )

    # Normalized spatial Shannon entropy over rectified heatmap
    probs = pos_flat / safe_mass.unsqueeze(-1)
    ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1) / math.log(
        max(h * w, 2)
    )
    entropy_relu = torch.where(
        total_mass > 1e-8, ent.clamp(0.0, 1.0), torch.ones_like(scores)
    )

    hess_curv = (-0.5 * (hxx + hyy)).clamp(min=0.0)
    hm_border_dist = torch.minimum(
        torch.minimum(px0, (w - 1) - px0), torch.minimum(py0, (h - 1) - py0)
    ).float()

    # Single fused D2H transfer for keypoints + all 6 uncertainty stats.
    packed = (
        torch.stack(
            [
                img_x,
                img_y,
                scores,
                hess_curv,
                mass_5x5,
                second_peak_ratio,
                entropy_relu,
                hm_border_dist,
            ],
            dim=-1,
        )
        .float()
        .cpu()
        .numpy()
    )
    keypoints = np.ascontiguousarray(packed[..., :3], dtype=np.float32)
    stats = {
        "vit_peak": np.ascontiguousarray(packed[..., 2], dtype=np.float32),
        "hess_curv": np.ascontiguousarray(packed[..., 3], dtype=np.float32),
        "mass_5x5": np.ascontiguousarray(packed[..., 4], dtype=np.float32),
        "second_peak_ratio": np.ascontiguousarray(packed[..., 5], dtype=np.float32),
        "entropy_relu": np.ascontiguousarray(packed[..., 6], dtype=np.float32),
        "hm_border_dist": np.ascontiguousarray(packed[..., 7], dtype=np.float32),
    }
    return keypoints, stats


def make_vitpose_refiner(
    frames_dir: Path,
    model_id: str = DEFAULT_REFINER,
    device: str = "cuda:0",
) -> Refiner:
    """Build a refiner that runs ViTPose on a camera's extracted frames.

    Args:
        frames_dir: Directory with ``frame_index.csv`` and frame images.
        model_id: Hugging Face ViTPose checkpoint.
        device: Torch device.

    Returns:
        A :data:`Refiner` callable (also exposes ``last_batch_stats``,
        ``last_image_size``, ``submit_prepare``, and ``run_prepared`` for
        visibility cues persistence and 1-batch-ahead async prefetch).
    """
    import inspect
    from concurrent.futures import Future, ThreadPoolExecutor

    import cv2
    import torch
    from transformers import VitPoseForPoseEstimation

    index = pd.read_csv(frames_dir / "frame_index.csv")
    names = dict(zip(index["frame_idx"].astype(int), index["image_name"]))
    on_cuda = str(device).startswith("cuda")
    if on_cuda:
        torch.backends.cudnn.benchmark = True
    model = VitPoseForPoseEstimation.from_pretrained(model_id).to(device).eval()
    dtype = torch.float16 if on_cuda else torch.float32
    model = model.to(dtype)
    needs_dataset_index = "dataset_index" in inspect.signature(model.forward).parameters

    pool = ThreadPoolExecutor(max_workers=8)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    def _read(frame_idx: int) -> np.ndarray:
        path = frames_dir / names[frame_idx]
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Failed to read frame image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _prepare(
        batch: list[tuple[int, np.ndarray]],
    ) -> tuple[
        list[tuple[int, np.ndarray]],
        list[int],
        Any,
        np.ndarray | None,
        tuple[int, int] | None,
    ]:
        norm_batch = [(f, np.asarray(b, dtype=float).reshape(-1, 4)) for f, b in batch]
        keep = [i for i, (_, b) in enumerate(norm_batch) if len(b)]
        if not keep:
            return norm_batch, keep, None, None, None
        images = list(pool.map(_read, [norm_batch[i][0] for i in keep]))
        img_sz: tuple[int, int] | None = None
        if images:
            h_img, w_img = images[0].shape[:2]
            img_sz = (int(w_img), int(h_img))
        crops_np = np.concatenate(
            [crop_people(img, norm_batch[i][1]) for img, i in zip(images, keep)]
        )
        boxes = np.concatenate([norm_batch[i][1] for i in keep])
        crops_t = torch.from_numpy(crops_np)
        if on_cuda:
            crops_t = crops_t.pin_memory()
        return norm_batch, keep, crops_t, boxes, img_sz

    def _run_prepared(
        prepared: tuple[
            list[tuple[int, np.ndarray]],
            list[int],
            Any,
            np.ndarray | None,
            tuple[int, int] | None,
        ],
    ) -> list[list[np.ndarray]]:
        norm_batch, keep, crops_t, boxes, img_sz = prepared
        results: list[list[np.ndarray]] = [[] for _ in norm_batch]
        batch_stats: list[list[dict[str, np.ndarray]]] = [[] for _ in norm_batch]
        if not keep or crops_t is None or boxes is None:
            refine.last_batch_stats = batch_stats  # type: ignore[attr-defined]
            return results
        if img_sz is not None:
            refine.last_image_size = img_sz  # type: ignore[attr-defined]
        with torch.inference_mode():
            pixels = normalize_crops(crops_t, device, dtype)
            kwargs: dict[str, Any] = {}
            if needs_dataset_index:  # ViTPose-plus: index 0 selects COCO-17
                kwargs["dataset_index"] = torch.zeros(
                    len(boxes), dtype=torch.int64, device=device
                )
            heatmaps = model(pixel_values=pixels, **kwargs).heatmaps
            keypoints, stats = decode_heatmaps(heatmaps, boxes, return_stats=True)
        start = 0
        for i in keep:
            n = len(norm_batch[i][1])
            results[i] = list(keypoints[start : start + n])
            batch_stats[i] = [{k: stats[k][start + j] for k in stats} for j in range(n)]
            start += n
        refine.last_batch_stats = batch_stats  # type: ignore[attr-defined]
        return results

    def submit_prepare(batch: list[tuple[int, np.ndarray]]) -> Future[Any]:
        return prefetch_pool.submit(_prepare, batch)

    def run_prepared(future: Future[Any]) -> list[list[np.ndarray]]:
        return _run_prepared(future.result())

    def refine(batch: list[tuple[int, np.ndarray]]) -> list[list[np.ndarray]]:
        return _run_prepared(_prepare(batch))

    def close() -> None:
        prefetch_pool.shutdown(wait=True)
        pool.shutdown(wait=True)

    refine.close = close  # type: ignore[attr-defined]
    refine.submit_prepare = submit_prepare  # type: ignore[attr-defined]
    refine.run_prepared = run_prepared  # type: ignore[attr-defined]
    refine.last_batch_stats = None  # type: ignore[attr-defined]
    refine.last_image_size = None  # type: ignore[attr-defined]
    return refine


def refine_pose_csv(
    camera_dir: Path,
    *,
    tracks_input: str = "tracks_2d_filtered.csv",
    pose_input: str = "pose_3d_filtered.csv",
    pose_output: str = "pose_3d_refined.csv",
    summary_output: str = "keypoint_refinement_summary.json",
    cues_output: str | None = DEFAULT_CUES_OUTPUT,
    model: str = DEFAULT_REFINER,
    device: str = "auto",
    image_size: tuple[int, int] | None = None,
    refiner: Refiner | None = None,
) -> dict[str, Any]:
    """Refine a camera's CSV pose table and persist ``intermediate/visibility_cues.npz``."""
    from gaze_analysis.config import frame_image_size

    camera_dir = Path(camera_dir)
    tracks = pd.read_csv(camera_dir / tracks_input)
    pose = pd.read_csv(camera_dir / pose_input)

    resolved_size = image_size
    if resolved_size is None and (camera_dir / "frames").is_dir():
        probed = frame_image_size(camera_dir, (0, 0))
        if probed != (0, 0):
            resolved_size = probed

    cues_path: Path | None = None
    if cues_output:
        cp = Path(cues_output)
        cues_path = cp if cp.is_absolute() else (camera_dir / cp)

    owns_refiner = refiner is None
    active_refiner = refiner
    if active_refiner is None:
        from video_inference.device import resolve_device

        dev = device
        if not dev.startswith("cuda:"):
            dev = resolve_device(dev)
        if dev == "cuda":
            dev = "cuda:0"
        active_refiner = make_vitpose_refiner(
            camera_dir / "frames", model_id=model, device=dev
        )
    try:
        refined, summary = refine_pose_table(
            tracks,
            pose,
            active_refiner,
            image_size=resolved_size,
            cues_output_path=cues_path,
        )
    finally:
        if owns_refiner:
            close_fn = getattr(active_refiner, "close", None)
            if callable(close_fn):
                close_fn()

    refined.to_csv(camera_dir / pose_output, index=False)
    summary["model"] = model
    (camera_dir / summary_output).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """Refine a camera's parent/child keypoints with ViTPose."""
    parser = argparse.ArgumentParser(
        description="Re-estimate parent and child keypoints with a stronger pose model."
    )
    parser.add_argument("--camera-dir", type=Path, required=True)
    parser.add_argument("--tracks-input", default="tracks_2d_filtered.csv")
    parser.add_argument("--pose-input", default="pose_3d_filtered.csv")
    parser.add_argument("--pose-output", default="pose_3d_refined.csv")
    parser.add_argument("--summary-output", default="keypoint_refinement_summary.json")
    parser.add_argument("--cues-output", default=DEFAULT_CUES_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_REFINER)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    summary = refine_pose_csv(
        args.camera_dir,
        tracks_input=args.tracks_input,
        pose_input=args.pose_input,
        pose_output=args.pose_output,
        summary_output=args.summary_output,
        cues_output=args.cues_output,
        model=args.model,
        device=args.device,
    )
    print(
        f"[refine] {args.camera_dir.name}: refined keypoints for {summary['share_refined']:.0%} "
        f"of {summary['persons']} person-frames."
    )


if __name__ == "__main__":
    main()

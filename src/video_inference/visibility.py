"""Multi-cue keypoint visibility scoring (pure NumPy/Python, zero GPU deps).

Combines three graceful tiers of visibility evidence into a calibrated
``visibility_score`` in ``[0, 1]`` and categorical ``vis_state``
(``"visible"``, ``"inferred"``, ``"occluded"``, ``"out_of_frame"``) while
keeping all coordinates finite and lossless:

- **Tier 1 (always on, 0 GPU):** YOLO/ViTPose consensus peak, cross-model
  disagreement ``d_yv``, optional YOLO26 RLE ``sigma``, ViTPose 64x48 heatmap
  uncertainty (DARK Hessian curvature, bimodality, 5x5 mass concentration,
  heatmap border distance), frame-edge OOB kill & soft border taper,
  lower-body bbox containment (without aspect-ratio heuristics), and a
  5-pillar toddler-safe kinematic gate.
- **Tier 2 (optional, 0 marginal GPU when shared with gaze):** DA3METRIC-LARGE
  asymmetric depth occlusion relative to upper-body head+shoulder p75 depth.
- **Tier 3 (optional, close-contact windows):** SAM 2.1 post-decode mask
  containment (eroded partner mask + distance outside 3-px-dilated self mask).

Every optional factor defaults to ``1.0`` when its upstream cue is absent.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VISIBILITY_VERSION = "1.0.0"
VALID_VIS_STATES: tuple[str, ...] = (
    "visible",
    "inferred",
    "occluded",
    "out_of_frame",
)
DEFAULT_VIS_THRESHOLD = 0.30

UPPER_BODY_KP_INDICES: tuple[int, ...] = tuple(range(11))
LOWER_BODY_KP_INDICES: tuple[int, ...] = (11, 12, 13, 14, 15, 16)
HIP_KP_INDICES: tuple[int, ...] = (11, 12)
HEAD_SHOULDER_KP_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)

_KP_NAME_TO_IDX: dict[str, int] = {f"kp_{k:03d}": k for k in range(17)}
_LOWER_BODY_MASK = np.zeros(17, dtype=bool)
_LOWER_BODY_MASK[list(LOWER_BODY_KP_INDICES)] = True


# ---------------------------------------------------------------------------
# Tier 1: Heatmap uncertainty, disagreement, RLE sigma, frame edge & bbox
# ---------------------------------------------------------------------------


def compute_heatmap_uncertainty_weight(
    *,
    hess_curv: np.ndarray | None = None,
    second_peak_ratio: np.ndarray | None = None,
    mass_5x5: np.ndarray | None = None,
    hm_border_dist: np.ndarray | None = None,
    entropy_relu: np.ndarray | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Compute ViTPose 64x48 heatmap uncertainty multiplier ``w_hm`` in ``(0, 1]``.

    Uses the empirically validated ramps:
    - ``hess_curv``: ``[0.12, 0.19] -> [0.25, 1.0]``
    - ``second_peak_ratio``: ``[0.30, 0.65] -> [1.0, 0.30]``
    - ``mass_5x5``: ``[0.25, 0.50] -> [0.35, 1.0]``
    - ``hm_border_dist <= 1``: ``0.50`` else ``1.0``
    - ``w_hm = curv_s**0.5 * bimodal_s**0.5 * conc_s**0.5 * hm_border_s``

    Missing or non-finite entries gracefully default to ``1.0``.
    """
    ref_shape = shape
    for arr in (hess_curv, second_peak_ratio, mass_5x5, hm_border_dist, entropy_relu):
        if arr is not None:
            ref_shape = np.asarray(arr).shape
            break
    if ref_shape is None:
        return np.ones((), dtype=np.float64)

    curv_s = np.ones(ref_shape, dtype=np.float64)
    if hess_curv is not None:
        hc = np.asarray(hess_curv, dtype=np.float64)
        valid = np.isfinite(hc)
        curv_s = np.where(
            valid,
            np.clip((hc - 0.12) / (0.19 - 0.12), 0.25, 1.0),
            1.0,
        )

    bimodal_s = np.ones(ref_shape, dtype=np.float64)
    if second_peak_ratio is not None:
        r2 = np.asarray(second_peak_ratio, dtype=np.float64)
        valid = np.isfinite(r2)
        bimodal_s = np.where(
            valid,
            np.clip((0.65 - r2) / (0.65 - 0.30), 0.30, 1.0),
            1.0,
        )

    conc_s = np.ones(ref_shape, dtype=np.float64)
    if mass_5x5 is not None:
        m5 = np.asarray(mass_5x5, dtype=np.float64)
        valid = np.isfinite(m5)
        conc_s = np.where(
            valid,
            np.clip((m5 - 0.25) / (0.50 - 0.25), 0.35, 1.0),
            1.0,
        )
    elif entropy_relu is not None:
        ent = np.asarray(entropy_relu, dtype=np.float64)
        valid = np.isfinite(ent)
        conc_s = np.where(
            valid,
            np.clip((0.85 - ent) / (0.85 - 0.62), 0.35, 1.0),
            1.0,
        )

    hm_border_s = np.ones(ref_shape, dtype=np.float64)
    if hm_border_dist is not None:
        bd = np.asarray(hm_border_dist, dtype=np.float64)
        valid = np.isfinite(bd)
        hm_border_s = np.where(valid & (bd <= 1.0), 0.50, 1.0)

    w_hm = (curv_s**0.5) * (bimodal_s**0.5) * (conc_s**0.5) * hm_border_s
    return np.clip(w_hm, 0.0, 1.0)


def compute_vitpose_vis(
    vit_peak: np.ndarray,
    stats: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Calibrated ViTPose per-joint visibility ``clamp01(vit_peak) * w_hm``."""
    peak = np.clip(np.asarray(vit_peak, dtype=np.float64), 0.0, 1.0)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    if not stats:
        return peak
    w_hm = compute_heatmap_uncertainty_weight(
        hess_curv=stats.get("hess_curv"),
        second_peak_ratio=stats.get("second_peak_ratio"),
        mass_5x5=stats.get("mass_5x5"),
        hm_border_dist=stats.get("hm_border_dist"),
        entropy_relu=stats.get("entropy_relu"),
        shape=peak.shape,
    )
    return np.clip(peak * w_hm, 0.0, 1.0)


def compute_disagreement_weight(
    d_yv: np.ndarray | None,
    box_scale: np.ndarray,
) -> np.ndarray:
    """Soft cross-model disagreement weight from ``||kp_yolo - kp_vit|| / scale``."""
    if d_yv is None:
        return np.ones(box_scale.shape, dtype=np.float64)
    dist = np.asarray(d_yv, dtype=np.float64)
    scale = np.maximum(np.asarray(box_scale, dtype=np.float64), 20.0)
    valid = np.isfinite(dist) & (dist >= 0.0) & np.isfinite(scale)
    d_norm = np.where(valid, dist / scale, 0.0)
    weight = np.clip(1.0 - 0.65 * (d_norm - 0.10) / 0.25, 0.35, 1.0)
    return np.where(valid, weight, 1.0)


def compute_rle_sigma_weight(
    rle_sigma: np.ndarray | None,
    box_scale: np.ndarray,
) -> np.ndarray:
    """Soft YOLO26 RLE uncertainty weight from ``hypot(sigma_x, sigma_y) / scale``."""
    if rle_sigma is None:
        return np.ones(box_scale.shape, dtype=np.float64)
    sig = np.asarray(rle_sigma, dtype=np.float64)
    if sig.shape[-1] == 2:
        mag = np.hypot(sig[..., 0], sig[..., 1])
    else:
        mag = sig
    scale = np.maximum(np.asarray(box_scale, dtype=np.float64), 20.0)
    valid = np.isfinite(mag) & (mag > 0.0) & np.isfinite(scale)
    sig_norm = np.where(valid, mag / scale, 0.0)
    weight = np.clip(1.0 - 0.45 * (sig_norm - 0.06) / 0.18, 0.55, 1.0)
    return np.where(valid, weight, 1.0)


def compute_frame_edge_weight(
    xy: np.ndarray,
    image_size: tuple[int, int] | None,
    *,
    border_px: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute frame-edge multiplier ``w_edge`` and boolean ``out_of_frame`` mask.

    - Coordinates strictly outside ``[0, W] x [0, H]`` (or non-finite) get
      ``w_edge = 0.0`` and ``out_of_frame = True``.
    - Coordinates inside or on the exact clamped boundary ``[0, W] x [0, H]``
      within ``border_px`` (default ``12 px``) of any edge get a symmetric
      soft linear ramp ``0.5 .. 1.0`` (exact ``0.50`` at ``x == 0``, ``x == W``,
      ``y == 0``, and ``y == H``).
    """
    pts = np.asarray(xy, dtype=np.float64)
    x = pts[..., 0]
    y = pts[..., 1]
    non_finite = (~np.isfinite(x)) | (~np.isfinite(y))
    if image_size is None:
        return np.where(non_finite, 0.0, 1.0), non_finite
    img_w, img_h = float(image_size[0]), float(image_size[1])
    if img_w <= 0.0 or img_h <= 0.0:
        return np.where(non_finite, 0.0, 1.0), non_finite

    oob = non_finite | (x < 0.0) | (x > img_w) | (y < 0.0) | (y > img_h)
    safe_x = np.where(oob, 0.0, x)
    safe_y = np.where(oob, 0.0, y)
    min_edge = np.minimum(
        np.minimum(safe_x, np.maximum(0.0, img_w - safe_x)),
        np.minimum(safe_y, np.maximum(0.0, img_h - safe_y)),
    )
    if border_px > 0.0:
        ramp = 0.5 + 0.5 * np.clip(min_edge / float(border_px), 0.0, 1.0)
    else:
        ramp = np.ones_like(safe_x)
    w_edge = np.where(oob, 0.0, ramp)
    return w_edge, oob


def compute_bbox_containment_weight(
    xy: np.ndarray,
    boxes_xyxy: np.ndarray,
) -> np.ndarray:
    """Compute bbox containment multiplier ``w_box`` for lower and upper body.

    - Lower-body joints (``kp_11..16``) decay linearly over
      ``out_box_px / max(bw, bh)`` in ``[0.02, 0.10]`` (``1.0 -> 0.15``) and
      drop to ``0.0`` when ``below_box_frac > 0.08``, ``below_box_px > 20.0``
      (absolute pixel cap for tall standing boxes), or ``out_frac > 0.15``.
    - Upper-body joints (``kp_0..10``) stay ``1.0`` up to ``out_frac <= 0.15``
      (preserving reaching arms/hands), decay gently over ``[0.15, 0.40]``
      (``1.0 -> 0.15``) to suppress partner bleed outside own bbox, and drop to
      ``0.0`` when ``out_frac > 0.45``.
    - Never uses ``bh / bw`` aspect ratio.
    """
    pts = np.asarray(xy, dtype=np.float64)
    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    w_box = np.ones(pts.shape[:-1], dtype=np.float64)

    x1 = boxes[..., 0:1]
    y1 = boxes[..., 1:2]
    x2 = boxes[..., 2:3]
    y2 = boxes[..., 3:4]
    bw = x2 - x1
    bh = y2 - y1
    valid_box = (
        np.isfinite(x1)
        & np.isfinite(y1)
        & np.isfinite(x2)
        & np.isfinite(y2)
        & (bw > 0.0)
        & (bh > 0.0)
    )
    if not np.any(valid_box):
        return w_box

    x = pts[..., 0]
    y = pts[..., 1]
    valid_pt = np.isfinite(x) & np.isfinite(y)
    safe_bw = np.where(valid_box, bw, 1.0)
    safe_bh = np.where(valid_box, bh, 1.0)
    box_scale = np.maximum(safe_bw, safe_bh)

    dx = np.maximum(0.0, np.maximum(x1 - x, x - x2))
    dy = np.maximum(0.0, np.maximum(y1 - y, y - y2))
    out_px = np.hypot(dx, dy)
    out_frac = out_px / box_scale
    below_px = np.maximum(0.0, y - y2)
    below_frac = below_px / safe_bh

    lower_decay = 1.0 - 0.85 * np.clip((out_frac - 0.02) / (0.10 - 0.02), 0.0, 1.0)
    lower_w = np.where(
        (below_frac > 0.08) | (below_px > 20.0) | (out_frac > 0.15), 0.0, lower_decay
    )

    upper_decay = 1.0 - 0.85 * np.clip((out_frac - 0.15) / (0.40 - 0.15), 0.0, 1.0)
    upper_w = np.where(out_frac > 0.45, 0.0, upper_decay)

    raw_w = np.where(_LOWER_BODY_MASK, lower_w, upper_w)
    apply_mask = valid_box & valid_pt
    return np.where(apply_mask, raw_w, 1.0)


# ---------------------------------------------------------------------------
# Tier 2: DA3METRIC-LARGE asymmetric depth factor
# ---------------------------------------------------------------------------


def _rolling_median_time(
    timestamps: np.ndarray,
    values: np.ndarray,
    half_window_s: float = 0.6,
) -> np.ndarray:
    """Temporal median filter over ``±half_window_s``, ignoring NaNs and <= 0."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    t_arr = np.asarray(timestamps, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    left = np.searchsorted(t_arr, t_arr - half_window_s, side="left")
    right = np.searchsorted(t_arr, t_arr + half_window_s, side="right")
    widths = right - left
    max_w = int(widths.max())
    if max_w <= 0:
        return out

    valid_mask = np.isfinite(v_arr) & (v_arr > 0.0)
    if max_w <= 128:
        clean_v = np.where(valid_mask, v_arr, np.inf)
        offsets = np.arange(max_w, dtype=np.int64)[None, :]
        in_win = offsets < widths[:, None]
        idx = np.minimum(left[:, None] + offsets, n - 1)
        win = np.where(in_win, clean_v[idx], np.inf)
        win_sorted = np.sort(win, axis=1)
        cnt = np.sum(np.isfinite(win_sorted), axis=1)
        has_v = cnt > 0
        if np.any(has_v):
            r_idx = np.flatnonzero(has_v)
            c_v = cnt[r_idx]
            lo = (c_v - 1) // 2
            hi = c_v // 2
            out[r_idx] = 0.5 * (win_sorted[r_idx, lo] + win_sorted[r_idx, hi])
        return out

    for i in range(n):
        seg = v_arr[left[i] : right[i]]
        valid = seg[valid_mask[left[i] : right[i]]]
        if valid.size > 0:
            out[i] = float(np.median(valid))
    return out


def compute_depth_weight(
    kp_depth_m: np.ndarray,
    *,
    timestamps: np.ndarray | None = None,
    conf: np.ndarray | None = None,
    z_ref_m: np.ndarray | None = None,
    heatmap_weight: np.ndarray | None = None,
    vit_peak: np.ndarray | None = None,
    ref_conf_thr: float = 0.35,
    temporal_half_window_s: float = 0.6,
) -> np.ndarray:
    """Compute Tier-2 asymmetric depth occlusion multiplier ``w_depth``.

    Reference depth ``Z_ref`` is the 75th percentile of confident head+shoulder
    keypoints (``kp_000..006``, ``conf >= 0.35``), temporally median-filtered
    over ``±0.6 s`` when ``timestamps`` are supplied.

    - Foreground occluder (``dz < 0``): ``e_fg = max(0, -dz - tau_fg) / 0.25``
      where ``tau_fg = 0.20 m`` by default, relaxed to ``0.60 m`` on limbs
      (``kp_007..016``) when ViTPose reports a sharp, confident unimodal peak
      (``heatmap_weight >= 0.70`` and ``vit_peak >= 0.65``) so physically
      visible seated side-profile knees/ankles/reaching arms projecting
      ``0.35–0.56 m`` closer than the torso are not falsely erased.
    - Background bleed (``dz > 0``): ``e_bg = max(0, dz - tau_bg) / 0.35``
      with ``tau_bg = 0.30 m`` for hips/upper body and ``0.55 m`` for
      knees/ankles (``kp_13..16``).
    - ``w_depth = exp(-1.5 * max(e_fg, e_bg)^2)``.
    """
    z_kp = np.asarray(kp_depth_m, dtype=np.float64)
    n_rows = z_kp.shape[0]
    w_depth = np.ones_like(z_kp, dtype=np.float64)
    if n_rows == 0:
        return w_depth

    if z_ref_m is not None:
        z_ref = np.asarray(z_ref_m, dtype=np.float64).reshape(n_rows)
    else:
        z_ref_raw = np.full(n_rows, np.nan, dtype=np.float64)
        hs_z = z_kp[:, HEAD_SHOULDER_KP_INDICES]
        if conf is not None:
            hs_c = np.asarray(conf, dtype=np.float64)[:, HEAD_SHOULDER_KP_INDICES]
            hs_valid = np.isfinite(hs_z) & (hs_z > 0.0) & (hs_c >= ref_conf_thr)
        else:
            hs_valid = np.isfinite(hs_z) & (hs_z > 0.0)
        # Vectorized exact 75th percentile (linear interpolation matching np.percentile)
        hs_sorted = np.sort(np.where(hs_valid, hs_z, np.inf), axis=1)
        cnt = np.sum(hs_valid, axis=1)
        has_v = cnt > 0
        if np.any(has_v):
            r_idx = np.flatnonzero(has_v)
            c_v = cnt[r_idx]
            pos = 0.75 * (c_v - 1)
            lo = np.floor(pos).astype(np.int64)
            hi = np.ceil(pos).astype(np.int64)
            frac = pos - lo
            z_ref_raw[r_idx] = (1.0 - frac) * hs_sorted[r_idx, lo] + frac * hs_sorted[
                r_idx, hi
            ]
        if timestamps is not None and len(timestamps) == n_rows and n_rows > 1:
            z_ref = _rolling_median_time(
                timestamps, z_ref_raw, half_window_s=temporal_half_window_s
            )
            z_ref = np.where(np.isfinite(z_ref), z_ref, z_ref_raw)
        else:
            z_ref = z_ref_raw

    tau_bg = np.full(17, 0.30, dtype=np.float64)
    tau_bg[[13, 14, 15, 16]] = 0.55
    tau_fg = np.full((n_rows, 17), 0.20, dtype=np.float64)
    if heatmap_weight is not None and vit_peak is not None:
        w_hm_arr = np.asarray(heatmap_weight, dtype=np.float64)
        vp_arr = np.asarray(vit_peak, dtype=np.float64)
        sharp_limb = (
            np.isfinite(w_hm_arr)
            & np.isfinite(vp_arr)
            & (w_hm_arr >= 0.70)
            & (vp_arr >= 0.65)
        )
        limb_cols = np.zeros(17, dtype=bool)
        limb_cols[7:17] = True
        tau_fg = np.where(sharp_limb & limb_cols[None, :], 0.60, tau_fg)

    valid = (
        np.isfinite(z_kp)
        & (z_kp > 0.0)
        & np.isfinite(z_ref)[:, None]
        & (z_ref[:, None] > 0.0)
    )
    dz = np.where(valid, z_kp - z_ref[:, None], 0.0)
    e_fg = np.maximum(0.0, (-dz) - tau_fg) / 0.25
    e_bg = np.maximum(0.0, dz - tau_bg[None, :]) / 0.35
    exceed = np.maximum(e_fg, e_bg)
    w_calc = np.exp(-1.5 * (exceed**2))
    return np.where(valid, np.clip(w_calc, 0.0, 1.0), 1.0)


# ---------------------------------------------------------------------------
# Tier 3: SAM 2.1 post-decode mask factor
# ---------------------------------------------------------------------------


def extract_keypoint_mask_cues(
    masks_by_frame: dict[int, dict[int, np.ndarray]],
    pose_df: pd.DataFrame,
    *,
    self_dilate_px: int = 3,
    other_erode_px: int = 2,
) -> dict[str, np.ndarray]:
    """Sample post-decode SAM 2.1 mask cues (``in_other_eroded``, ``d_out_self_dil3``)."""
    from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

    if pose_df.empty or not masks_by_frame:
        return {
            "frame_idx": np.zeros(0, dtype=np.int32),
            "track_id": np.zeros(0, dtype=np.int32),
            "in_other_eroded": np.zeros((0, 17), dtype=bool),
            "d_out_self_dil3": np.zeros((0, 17), dtype=np.float32),
        }

    def _disk(r: int) -> np.ndarray:
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        return (xx * xx + yy * yy) <= (r * r)

    dil_struct = _disk(max(1, int(self_dilate_px))) if self_dilate_px > 0 else None
    ero_struct = _disk(max(1, int(other_erode_px))) if other_erode_px > 0 else None

    # Precompute per-frame distance transforms and eroded other masks once per frame.
    frame_precomp: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for fidx, track_masks in masks_by_frame.items():
        if not track_masks:
            continue
        tids = list(track_masks.keys())
        frame_precomp[int(fidx)] = {}
        for tid in tids:
            m_self = np.asarray(track_masks[tid], dtype=bool)
            if m_self.ndim != 2 or not m_self.any():
                continue
            m_self_dil = (
                binary_dilation(m_self, structure=dil_struct)
                if dil_struct is not None
                else m_self
            )
            dist_out = distance_transform_edt(~m_self_dil).astype(np.float32)

            m_other = np.zeros_like(m_self, dtype=bool)
            for otid in tids:
                if otid != tid:
                    om = np.asarray(track_masks[otid], dtype=bool)
                    if om.shape == m_self.shape:
                        m_other |= om
            if m_other.any() and ero_struct is not None:
                eroded = binary_erosion(m_other, structure=ero_struct, border_value=1)
                m_other_ero = eroded if eroded.any() else m_other
            else:
                m_other_ero = m_other
            frame_precomp[int(fidx)][int(tid)] = (m_other_ero, dist_out)

    f_list: list[int] = []
    t_list: list[int] = []
    other_list: list[np.ndarray] = []
    dout_list: list[np.ndarray] = []

    kp_idx_series = pose_df["keypoint_name"].map(_KP_NAME_TO_IDX)
    work = pose_df.assign(_k=kp_idx_series)
    for (fidx, tid), grp in work.groupby(["frame_idx", "track_id"], sort=True):
        f_int, t_int = int(fidx), int(tid)
        per_t = frame_precomp.get(f_int, {}).get(t_int)
        if per_t is None:
            continue
        m_other_ero, dist_out = per_t
        img_h, img_w = dist_out.shape
        in_other = np.zeros(17, dtype=bool)
        d_out = np.full(17, np.nan, dtype=np.float32)
        ks = grp["_k"].to_numpy()
        xs = grp["x_m"].to_numpy(dtype=np.float64)
        ys = grp["y_m"].to_numpy(dtype=np.float64)
        for k_val, x_val, y_val in zip(ks, xs, ys):
            if pd.isna(k_val) or not (np.isfinite(x_val) and np.isfinite(y_val)):
                continue
            k_int = int(k_val)
            ix = int(np.clip(round(float(x_val)), 0, img_w - 1))
            iy = int(np.clip(round(float(y_val)), 0, img_h - 1))
            in_other[k_int] = bool(m_other_ero[iy, ix])
            d_out[k_int] = float(dist_out[iy, ix])
        f_list.append(f_int)
        t_list.append(t_int)
        other_list.append(in_other)
        dout_list.append(d_out)

    if not f_list:
        return {
            "frame_idx": np.zeros(0, dtype=np.int32),
            "track_id": np.zeros(0, dtype=np.int32),
            "in_other_eroded": np.zeros((0, 17), dtype=bool),
            "d_out_self_dil3": np.zeros((0, 17), dtype=np.float32),
        }
    return {
        "frame_idx": np.asarray(f_list, dtype=np.int32),
        "track_id": np.asarray(t_list, dtype=np.int32),
        "in_other_eroded": np.stack(other_list, axis=0),
        "d_out_self_dil3": np.stack(dout_list, axis=0),
    }


def compute_mask_weight(
    in_other_eroded: np.ndarray | None,
    d_out_self_dil3: np.ndarray | None,
    *,
    c_vit: np.ndarray | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Compute Tier-3 SAM 2.1 post-decode mask multiplier ``w_mask``.

    - Inside eroded ``M_other``: ``0.0`` if ``c_vit < 0.75`` else ``0.10``.
    - Else inside ``M_self_dil3`` (``d_out <= 0``): ``1.0``.
    - Else outside ``M_self_dil3``: ``exp(-(d_out / 10.0)^2)``.
    - Missing/NaN mask frames default to ``1.0``.
    """
    ref_shape = shape
    if ref_shape is None:
        if d_out_self_dil3 is not None:
            ref_shape = np.asarray(d_out_self_dil3).shape
        elif in_other_eroded is not None:
            ref_shape = np.asarray(in_other_eroded).shape
        else:
            return np.ones((), dtype=np.float64)

    w_mask = np.ones(ref_shape, dtype=np.float64)
    if d_out_self_dil3 is not None:
        d_out = np.asarray(d_out_self_dil3, dtype=np.float64)
        valid_d = np.isfinite(d_out) & (d_out >= 0.0)
        safe_d = np.where(valid_d, d_out, 0.0)
        w_self = np.where(safe_d <= 0.0, 1.0, np.exp(-((safe_d / 10.0) ** 2)))
        w_mask = np.where(valid_d, w_self, 1.0)

    if in_other_eroded is not None:
        in_other = np.asarray(in_other_eroded, dtype=bool)
        if c_vit is not None:
            cv = np.asarray(c_vit, dtype=np.float64)
            other_val = np.where(np.isfinite(cv) & (cv >= 0.75), 0.10, 0.0)
        else:
            other_val = np.zeros(ref_shape, dtype=np.float64)
        w_mask = np.where(in_other, other_val, w_mask)

    return np.clip(w_mask, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 5-Pillar Toddler-Safe Kinematic Gate (pure NumPy)
# ---------------------------------------------------------------------------


def _row_nanmedian_fast(mat: np.ndarray, min_valid: int = 1) -> np.ndarray:
    """Row-wise median ignoring non-finite values with zero RuntimeWarnings."""
    n = mat.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or mat.shape[1] == 0:
        return out
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=1)
    ok = cnt >= int(min_valid)
    if not np.any(ok):
        return out
    rows = np.flatnonzero(ok)
    sorted_vals = np.sort(np.where(fin[rows], mat[rows], np.inf), axis=1)
    c_v = cnt[rows]
    lo = (c_v - 1) // 2
    hi = c_v // 2
    r_local = np.arange(len(rows), dtype=np.int64)
    out[rows] = 0.5 * (sorted_vals[r_local, lo] + sorted_vals[r_local, hi])
    return out


def _rolling_median_5(values: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """5-tap rolling median across contiguous frames (<= 1.5 s span), ignoring NaNs."""
    n = len(values)
    if n == 0:
        return values.copy()
    v = np.asarray(values, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    win = np.full((n, 5), np.nan, dtype=np.float64)
    win[:, 2] = v
    for offset, col in ((-2, 0), (-1, 1), (1, 3), (2, 4)):
        if offset < 0:
            k = -offset
            if n > k:
                ok = (t[k:] - t[:-k]) <= 1.5
                win[k:, col] = np.where(ok, v[:-k], np.nan)
        else:
            k = offset
            if n > k:
                ok = (t[k:] - t[:-k]) <= 1.5
                win[:-k, col] = np.where(ok, v[k:], np.nan)
    med = _row_nanmedian_fast(win, min_valid=1)
    return np.where(np.isfinite(med), med, v)


def _pair_dist(
    xy: np.ndarray,
    conf: np.ndarray,
    u: int,
    v: int,
    conf_min: float,
) -> np.ndarray:
    """Euclidean distance between joints ``u`` and ``v``, NaN where invalid."""
    pu = xy[:, u, :]
    pv = xy[:, v, :]
    ok = (
        np.isfinite(pu[:, 0])
        & np.isfinite(pu[:, 1])
        & np.isfinite(pv[:, 0])
        & np.isfinite(pv[:, 1])
        & (conf[:, u] >= conf_min)
        & (conf[:, v] >= conf_min)
    )
    d = np.hypot(pv[:, 0] - pu[:, 0], pv[:, 1] - pu[:, 1])
    return np.where(ok, d, np.nan)


def compute_orthogonal_upper_scale(
    xy: np.ndarray,
    conf: np.ndarray,
    boxes: np.ndarray,
    timestamps: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Pillar 1: Self-calibrated upper-body orthogonal scale ``s_ortho(t)``.

    Uses orthogonal 3D upper-body axes (torso length & shoulder width), NEVER
    raw bounding-box height ``bh``, so seated/crouched toddlers keep ``s_ortho ~ 1``.
    Returns ``(s_ortho, l_torso_p85)``.
    """
    n = len(xy)
    if n == 0:
        return np.ones(0, dtype=np.float64), 40.0

    # Midpoints for shoulders (5, 6) and hips (11, 12)
    sho_ok = (
        (conf[:, 5] >= 0.30)
        & (conf[:, 6] >= 0.30)
        & np.isfinite(xy[:, 5, :]).all(axis=1)
        & np.isfinite(xy[:, 6, :]).all(axis=1)
    )
    hip_ok = (
        (conf[:, 11] >= 0.30)
        & (conf[:, 12] >= 0.30)
        & np.isfinite(xy[:, 11, :]).all(axis=1)
        & np.isfinite(xy[:, 12, :]).all(axis=1)
    )
    mid_sho = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
    mid_hip = 0.5 * (xy[:, 11, :] + xy[:, 12, :])

    l_torso_mid = np.where(
        sho_ok & hip_ok,
        np.hypot(mid_sho[:, 0] - mid_hip[:, 0], mid_sho[:, 1] - mid_hip[:, 1]),
        np.nan,
    )
    l_torso_l = _pair_dist(xy, conf, 5, 11, conf_min=0.30)
    l_torso_r = _pair_dist(xy, conf, 6, 12, conf_min=0.30)
    # Using min(left, right) torso side when both are valid prevents a single
    # stolen shoulder or hip from inflating s_ortho and masking torso stretch.
    both_sides = np.isfinite(l_torso_l) & np.isfinite(l_torso_r)
    l_torso = np.where(both_sides, np.minimum(l_torso_l, l_torso_r), l_torso_mid)
    l_sho = np.where(
        sho_ok,
        np.hypot(xy[:, 5, 0] - xy[:, 6, 0], xy[:, 5, 1] - xy[:, 6, 1]),
        np.nan,
    )
    l_ear = _pair_dist(xy, conf, 3, 4, conf_min=0.30)

    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    bw = np.where(np.isfinite(bw) & (bw > 1.0), bw, np.nan)
    bh = np.where(np.isfinite(bh) & (bh > 1.0), bh, np.nan)

    def _p85(arr: np.ndarray, high_mask: np.ndarray | None = None) -> float:
        if high_mask is not None:
            hi = arr[high_mask & np.isfinite(arr) & (arr > 1.0)]
            if hi.size >= 3:
                return float(np.percentile(hi, 85))
        valid = arr[np.isfinite(arr) & (arr > 1.0)]
        if valid.size > 0:
            return float(np.percentile(valid, 85))
        return float("nan")

    hi_torso = (
        (conf[:, 5] >= 0.50)
        & (conf[:, 6] >= 0.50)
        & (conf[:, 11] >= 0.50)
        & (conf[:, 12] >= 0.50)
    )
    hi_sho = (conf[:, 5] >= 0.50) & (conf[:, 6] >= 0.50)

    l_sho_p85 = _p85(l_sho, hi_sho)
    l_torso_p85 = _p85(l_torso, hi_torso)
    if not np.isfinite(l_torso_p85):
        if np.isfinite(l_sho_p85):
            l_torso_p85 = l_sho_p85 / 0.85
        elif np.any(np.isfinite(bh)):
            l_torso_p85 = max(10.0, 0.35 * float(np.nanmedian(bh)))
        else:
            l_torso_p85 = 40.0
    l_torso_p85 = max(l_torso_p85, 8.0)

    l_ear_p85 = _p85(l_ear)
    bw_med = float(np.nanmedian(bw)) if np.any(np.isfinite(bw)) else float("nan")

    r_torso = l_torso / l_torso_p85
    r_sho = (
        l_sho / l_sho_p85
        if np.isfinite(l_sho_p85) and l_sho_p85 > 1.0
        else np.full(n, np.nan)
    )
    # Guard against a multi-frame stolen shoulder/hip inflating r_ortho when
    # the orthogonal axis is healthy (not foreshortened).
    both_r = np.isfinite(r_torso) & np.isfinite(r_sho)
    sho_outlier = both_r & (r_torso >= 0.65) & (r_sho > 1.5 * r_torso)
    torso_outlier = both_r & (r_sho >= 0.65) & (r_torso > 1.5 * r_sho)
    r_ortho = np.where(
        sho_outlier,
        r_torso,
        np.where(torso_outlier, r_sho, np.fmax(r_torso, r_sho)),
    )

    # Fallback where neither torso nor shoulder is valid: ear width or bbox width (never bh).
    r_ear = (
        l_ear / l_ear_p85
        if np.isfinite(l_ear_p85) and l_ear_p85 > 1.0
        else np.full(n, np.nan)
    )
    r_bw = bw / bw_med if np.isfinite(bw_med) and bw_med > 1.0 else np.full(n, np.nan)
    fallback_stack = np.stack([r_ear, r_bw], axis=1)
    r_fallback = _row_nanmedian_fast(fallback_stack, min_valid=1)
    r_raw = np.where(np.isfinite(r_ortho), r_ortho, r_fallback)
    r_raw = np.where(np.isfinite(r_raw), r_raw, 1.0)

    s_ortho = _rolling_median_5(r_raw, timestamps)
    s_ortho = np.clip(np.where(np.isfinite(s_ortho), s_ortho, 1.0), 0.30, 3.5)
    return s_ortho, float(l_torso_p85)


def compute_bilateral_bone_priors(
    xy: np.ndarray,
    conf: np.ndarray,
    s_ortho: np.ndarray,
    l_torso_p85: float,
    *,
    is_child: bool = False,
) -> dict[str, float]:
    """Pillar 1: Bilateral per-track ``p85`` scale-normalized bone-length priors."""
    bone_groups: dict[str, tuple[tuple[int, int], ...]] = {
        "torso": ((5, 11), (6, 12)),
        "shoulder": ((5, 6),),
        "hip": ((11, 12),),
        "thigh": ((11, 13), (12, 14)),
        "shin": ((13, 15), (14, 16)),
        "uarm": ((5, 7), (6, 8)),
        "farm": ((7, 9), (8, 10)),
    }
    fallback_ratios = {
        "torso": 1.00,
        "shoulder": 0.85,
        "hip": 0.65,
        "thigh": 0.75 if is_child else 0.85,
        "shin": 0.85 if is_child else 0.93,
        "uarm": 0.70,
        "farm": 0.55,
    }
    floor_ratios = {
        "torso": 0.85,
        "shoulder": 0.85,
        "hip": 0.65,
        "thigh": 0.35,
        "shin": 0.35,
        "uarm": 0.35,
        "farm": 0.35,
    }
    n = len(xy)
    min_samples = min(15, max(5, n // 2)) if n >= 5 else 15
    priors: dict[str, float] = {}
    safe_s = np.maximum(s_ortho, 0.30)

    for name, pairs in bone_groups.items():
        floor_len = floor_ratios[name] * l_torso_p85
        pooled_hi: list[np.ndarray] = []
        pooled_mid: list[np.ndarray] = []
        for u, v in pairs:
            d_hi = _pair_dist(xy, conf, u, v, conf_min=0.70) / safe_s
            d_mid = _pair_dist(xy, conf, u, v, conf_min=0.50) / safe_s
            pooled_hi.append(d_hi[np.isfinite(d_hi) & (d_hi > 1.0)])
            pooled_mid.append(d_mid[np.isfinite(d_mid) & (d_mid > 1.0)])
        hi_vals = np.concatenate(pooled_hi) if pooled_hi else np.zeros(0)
        mid_vals = np.concatenate(pooled_mid) if pooled_mid else np.zeros(0)
        if hi_vals.size >= min_samples:
            priors[name] = max(float(np.percentile(hi_vals, 85)), floor_len)
        elif mid_vals.size >= min_samples:
            priors[name] = max(float(np.percentile(mid_vals, 85)), floor_len)
        else:
            priors[name] = max(fallback_ratios[name] * l_torso_p85, floor_len)
    return priors


def compute_kinematic_gate(
    xy: np.ndarray,
    conf: np.ndarray,
    timestamps: np.ndarray,
    boxes: np.ndarray,
    *,
    is_child: bool = False,
    partner_xy: np.ndarray | None = None,
    partner_conf: np.ndarray | None = None,
    partner_torso_px: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run the 5-pillar toddler-safe kinematic gate for one person track.

    Args:
        xy: ``(T, 17, 2)`` coordinates in pixels, sorted in time.
        conf: ``(T, 17)`` pre-kinematic visibility scores in ``[0, 1]``.
        timestamps: ``(T,)`` timestamps in seconds.
        boxes: ``(T, 4)`` person bounding boxes ``[x1, y1, x2, y2]`` (may contain NaNs).
        is_child: Used only as fallback bone ratio when fewer than 15 valid samples exist.
        partner_xy: Optional ``(T, 17, 2)`` aligned partner keypoints for partner-steal check.
        partner_conf: Optional ``(T, 17)`` aligned partner confidences.
        partner_torso_px: Optional ``(T,)`` partner torso length in pixels.

    Returns:
        ``(g_kin, diagnostics)`` where ``g_kin`` has shape ``(T, 17)`` in ``[0, 1]``
        and ``diagnostics`` exposes per-pillar multipliers (``g_stretch``, ``g_reach``,
        ``g_hier``, ``g_vel``, ``g_lr``, ``g_steal``, ``g_jball``, ``s_ortho``).
    """
    n = len(xy)
    if n == 0:
        empty = np.ones((0, 17), dtype=np.float64)
        return empty, {
            "g_stretch": empty,
            "g_reach": empty,
            "g_hier": empty,
            "g_vel": empty,
            "g_lr": empty,
            "g_steal": empty,
            "g_jball": empty,
            "s_ortho": np.ones(0, dtype=np.float64),
        }

    # Pillar 1: Orthogonal upper-body scale + bilateral p85 priors
    s_ortho, l_torso_p85 = compute_orthogonal_upper_scale(xy, conf, boxes, timestamps)
    priors = compute_bilateral_bone_priors(
        xy, conf, s_ortho, l_torso_p85, is_child=is_child
    )

    # Pillar 2: Foreshortening-safe stretch (ZERO lower bound!) + grandparent reachability
    g_stretch = np.ones((n, 17), dtype=np.float64)
    bone_specs: tuple[tuple[int, int, str], ...] = (
        (5, 7, "uarm"),
        (6, 8, "uarm"),
        (7, 9, "farm"),
        (8, 10, "farm"),
        (11, 13, "thigh"),
        (12, 14, "thigh"),
        (13, 15, "shin"),
        (14, 16, "shin"),
    )
    stretch_ratios = np.zeros((n, 17), dtype=np.float64)
    for u, v, bname in bone_specs:
        pu, pv = xy[:, u, :], xy[:, v, :]
        valid = (
            (conf[:, u] >= 0.30)
            & np.isfinite(pu[:, 0])
            & np.isfinite(pu[:, 1])
            & np.isfinite(pv[:, 0])
            & np.isfinite(pv[:, 1])
        )
        dist = np.hypot(pv[:, 0] - pu[:, 0], pv[:, 1] - pu[:, 1])
        ref = np.maximum(priors[bname] * s_ortho, 4.0)
        ratio = np.where(valid, dist / ref, 0.0)
        stretch_ratios[:, v] = np.maximum(stretch_ratios[:, v], ratio)
        g_v = np.clip(1.0 - 0.90 * (ratio - 1.40) / (1.65 - 1.40), 0.10, 1.0)
        g_stretch[:, v] = np.where(
            valid, np.minimum(g_stretch[:, v], g_v), g_stretch[:, v]
        )

    # Torso (5, 11)/(6, 12), shoulder (5, 6), and hip (11, 12) stretch checks.
    # Attributes blame to the lower-confidence or spatially outlying endpoint
    # (or both when ambiguous), killing 95% box-height torso/shoulder stretches.
    box_center = np.stack(
        [0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3])], axis=1
    )
    box_center_ok = np.isfinite(box_center).all(axis=1)
    core_kps: tuple[int, ...] = (0, 5, 6, 11, 12)
    core_bone_specs: tuple[tuple[int, int, str], ...] = (
        (5, 11, "torso"),
        (6, 12, "torso"),
        (5, 6, "shoulder"),
        (11, 12, "hip"),
    )
    for u, v, bname in core_bone_specs:
        pu, pv = xy[:, u, :], xy[:, v, :]
        valid = (
            (conf[:, u] >= 0.30)
            & (conf[:, v] >= 0.30)
            & np.isfinite(pu[:, 0])
            & np.isfinite(pu[:, 1])
            & np.isfinite(pv[:, 0])
            & np.isfinite(pv[:, 1])
        )
        dist = np.hypot(pv[:, 0] - pu[:, 0], pv[:, 1] - pu[:, 1])
        ref = np.maximum(priors[bname] * s_ortho, 4.0)
        ratio = np.where(valid, dist / ref, 0.0)
        bad = valid & (ratio > 1.40)
        if not np.any(bad):
            continue
        g_v = np.clip(1.0 - 0.90 * (ratio - 1.40) / (1.65 - 1.40), 0.10, 1.0)

        # Reference center from other confident core joints (fallback: box center).
        others = [j for j in core_kps if j != u and j != v]
        oth_x = np.stack(
            [
                np.where(
                    (conf[:, j] >= 0.30) & np.isfinite(xy[:, j, 0]),
                    xy[:, j, 0],
                    np.nan,
                )
                for j in others
            ],
            axis=1,
        )
        oth_y = np.stack(
            [
                np.where(
                    (conf[:, j] >= 0.30) & np.isfinite(xy[:, j, 1]),
                    xy[:, j, 1],
                    np.nan,
                )
                for j in others
            ],
            axis=1,
        )
        ref_cx = _row_nanmedian_fast(oth_x, min_valid=1)
        ref_cy = _row_nanmedian_fast(oth_y, min_valid=1)
        ref_cx = np.where(np.isfinite(ref_cx), ref_cx, box_center[:, 0])
        ref_cy = np.where(np.isfinite(ref_cy), ref_cy, box_center[:, 1])
        ref_ok = np.isfinite(ref_cx) & np.isfinite(ref_cy)

        du = np.hypot(pu[:, 0] - ref_cx, pu[:, 1] - ref_cy)
        dv = np.hypot(pv[:, 0] - ref_cx, pv[:, 1] - ref_cy)
        u_low_conf = conf[:, u] + 0.15 < conf[:, v]
        v_low_conf = conf[:, v] + 0.15 < conf[:, u]
        tie_conf = (~u_low_conf) & (~v_low_conf)
        u_far = tie_conf & ref_ok & (du > 1.35 * np.maximum(dv, 1.0))
        v_far = tie_conf & ref_ok & (dv > 1.35 * np.maximum(du, 1.0))
        ambig = tie_conf & (~u_far) & (~v_far)

        blame_u = bad & (u_low_conf | u_far | ambig)
        blame_v = bad & (v_low_conf | v_far | ambig)
        g_stretch[:, u] = np.where(
            blame_u, np.minimum(g_stretch[:, u], g_v), g_stretch[:, u]
        )
        g_stretch[:, v] = np.where(
            blame_v, np.minimum(g_stretch[:, v], g_v), g_stretch[:, v]
        )
        stretch_ratios[:, u] = np.where(
            blame_u, np.maximum(stretch_ratios[:, u], ratio), stretch_ratios[:, u]
        )
        stretch_ratios[:, v] = np.where(
            blame_v, np.maximum(stretch_ratios[:, v], ratio), stretch_ratios[:, v]
        )

    g_reach = np.ones((n, 17), dtype=np.float64)
    reach_specs: tuple[tuple[int, int, float, float], ...] = (
        (11, 15, 1.30, priors["thigh"] + priors["shin"]),
        (12, 16, 1.30, priors["thigh"] + priors["shin"]),
        (5, 9, 1.30, priors["uarm"] + priors["farm"]),
        (6, 10, 1.30, priors["uarm"] + priors["farm"]),
        (5, 13, 1.40, l_torso_p85 + priors["thigh"]),
        (6, 14, 1.40, l_torso_p85 + priors["thigh"]),
    )
    for gp, v, rho, base_len in reach_specs:
        pgp, pv = xy[:, gp, :], xy[:, v, :]
        valid = (
            (conf[:, gp] >= 0.50)
            & np.isfinite(pgp[:, 0])
            & np.isfinite(pgp[:, 1])
            & np.isfinite(pv[:, 0])
            & np.isfinite(pv[:, 1])
        )
        dist = np.hypot(pv[:, 0] - pgp[:, 0], pv[:, 1] - pgp[:, 1])
        lim = np.maximum(rho * base_len * s_ortho, 8.0)
        viol = valid & (dist > lim)
        g_reach[:, v] = np.where(viol, np.minimum(g_reach[:, v], 0.05), g_reach[:, v])

    # Torso & upper-body anchors for Pillars 4 & 5
    hip_valid = (
        (conf[:, 11] >= 0.30)
        & (conf[:, 12] >= 0.30)
        & np.isfinite(xy[:, 11, :]).all(axis=1)
        & np.isfinite(xy[:, 12, :]).all(axis=1)
    )
    sho_valid = (
        (conf[:, 5] >= 0.30)
        & (conf[:, 6] >= 0.30)
        & np.isfinite(xy[:, 5, :]).all(axis=1)
        & np.isfinite(xy[:, 6, :]).all(axis=1)
    )
    mid_hip = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    mid_sho = 0.5 * (xy[:, 5, :] + xy[:, 6, :])
    anchor = np.where(
        hip_valid[:, None],
        mid_hip,
        np.where(sho_valid[:, None], mid_sho, box_center),
    )
    anchor_ok = np.isfinite(anchor).all(axis=1)
    rel_xy = xy - anchor[:, None, :]

    # Head/shoulder/hip-specific torso anchors (avoiding self-anchor contamination)
    anchor_upper = np.where(
        sho_valid[:, None],
        mid_sho,
        np.where(hip_valid[:, None], mid_hip, box_center),
    )
    anchor_upper_ok = np.isfinite(anchor_upper).all(axis=1)
    rel_box_xy = xy - box_center[:, None, :]

    # Head-to-mid-shoulder stretch indicator used by g_steal for head kp_0..4
    head_stretch = np.zeros((n, 5), dtype=np.float64)
    head_ref_len = np.maximum(0.85 * l_torso_p85 * s_ortho, 4.0)
    for k in range(5):
        ok_h = sho_valid & np.isfinite(xy[:, k, :]).all(axis=1)
        dh = np.hypot(xy[:, k, 0] - mid_sho[:, 0], xy[:, k, 1] - mid_sho[:, 1])
        head_stretch[:, k] = np.where(ok_h, dh / head_ref_len, 0.0)

    # Pillar 4: Torso/box-relative velocity gate (all 17 joints) + L-R swap / dup + partner steal
    g_vel = np.ones((n, 17), dtype=np.float64)
    g_lr = np.ones((n, 17), dtype=np.float64)
    g_steal = np.ones((n, 17), dtype=np.float64)

    joint_bone_len: dict[int, float] = {
        0: 0.75 * l_torso_p85,
        1: 0.75 * l_torso_p85,
        2: 0.75 * l_torso_p85,
        3: 0.75 * l_torso_p85,
        4: 0.75 * l_torso_p85,
        5: 0.80 * l_torso_p85,
        6: 0.80 * l_torso_p85,
        7: priors["uarm"],
        8: priors["uarm"],
        # Wrists swing over full arm reach (uarm + farm); using toddler forearm
        # alone (~15-20 px) clipped genuine page-turning/reaching wrist motion.
        9: priors["uarm"] + priors["farm"],
        10: priors["uarm"] + priors["farm"],
        11: 0.80 * l_torso_p85,
        12: 0.80 * l_torso_p85,
        13: priors["thigh"],
        14: priors["thigh"],
        15: priors["shin"],
        16: priors["shin"],
    }

    dt_all = np.diff(timestamps) if n > 1 else np.zeros(0, dtype=np.float64)
    pos_dt = dt_all[dt_all > 1e-6]
    med_dt = float(np.median(pos_dt)) if pos_dt.size > 0 else 0.2
    dt_scale_med = float(np.sqrt(max(med_dt, 0.05) / 0.2))

    def _vel_spike_mask(
        rk: np.ndarray,
        valid_k: np.ndarray,
        denom: np.ndarray,
        scale_prev: np.ndarray,
        scale_next: np.ndarray,
    ) -> np.ndarray:
        nb_x = np.full((n, 4), np.nan, dtype=np.float64)
        nb_y = np.full((n, 4), np.nan, dtype=np.float64)
        for col, off in enumerate((-2, -1, 1, 2)):
            if off < 0:
                s = -off
                if n > s:
                    ok = valid_k[:-s] & ((timestamps[s:] - timestamps[:-s]) <= 1.0)
                    nb_x[s:, col] = np.where(ok, rk[:-s, 0], np.nan)
                    nb_y[s:, col] = np.where(ok, rk[:-s, 1], np.nan)
            else:
                s = off
                if n > s:
                    ok = valid_k[s:] & ((timestamps[s:] - timestamps[:-s]) <= 1.0)
                    nb_x[:-s, col] = np.where(ok, rk[s:, 0], np.nan)
                    nb_y[:-s, col] = np.where(ok, rk[s:, 1], np.nan)
        nb_cnt = np.sum(np.isfinite(nb_x), axis=1)
        med_x = _row_nanmedian_fast(nb_x, min_valid=2)
        med_y = _row_nanmedian_fast(nb_y, min_valid=2)
        ok_med = valid_k & (nb_cnt >= 2)
        dev_med = np.where(
            ok_med,
            np.hypot(
                np.where(ok_med, rk[:, 0] - med_x, 0.0),
                np.where(ok_med, rk[:, 1] - med_y, 0.0),
            )
            / (denom * dt_scale_med),
            0.0,
        )

        d_prev = np.full(n, np.nan, dtype=np.float64)
        d_next = np.full(n, np.nan, dtype=np.float64)
        ok_prev = valid_k[1:] & valid_k[:-1] & (dt_all > 0.0) & (dt_all <= 1.0)
        step_d = np.hypot(
            np.where(ok_prev, rk[1:, 0] - rk[:-1, 0], 0.0),
            np.where(ok_prev, rk[1:, 1] - rk[:-1, 1], 0.0),
        )
        d_prev[1:] = np.where(ok_prev, step_d / (denom[1:] * scale_prev[1:]), np.nan)
        d_next[:-1] = np.where(ok_prev, step_d / (denom[:-1] * scale_next[:-1]), np.nan)
        both_steps = np.isfinite(d_prev) & np.isfinite(d_next)
        step_min = np.where(both_steps, np.minimum(d_prev, d_next), 0.0)
        return (dev_med > 0.75) | (step_min > 0.75)

    if n >= 3:
        dt_prev = np.empty(n, dtype=np.float64)
        dt_prev[0] = np.inf
        dt_prev[1:] = dt_all
        dt_next = np.empty(n, dtype=np.float64)
        dt_next[-1] = np.inf
        dt_next[:-1] = dt_all
        scale_prev = np.sqrt(
            np.maximum(np.where(np.isfinite(dt_prev), dt_prev, 0.2), 0.05) / 0.2
        )
        scale_next = np.sqrt(
            np.maximum(np.where(np.isfinite(dt_next), dt_next, 0.2), 0.05) / 0.2
        )

        # Determine frames where box_center itself is temporally smooth (zero
        # box glitch or abrupt standing->seated box shrink), so rel_box_xy can
        # catch simultaneous multi-joint torso/head spikes cleanly.
        bc_nb_x = np.full((n, 4), np.nan, dtype=np.float64)
        bc_nb_y = np.full((n, 4), np.nan, dtype=np.float64)
        for col, off in enumerate((-2, -1, 1, 2)):
            if off < 0:
                s = -off
                if n > s:
                    ok = box_center_ok[:-s] & (
                        (timestamps[s:] - timestamps[:-s]) <= 1.0
                    )
                    bc_nb_x[s:, col] = np.where(ok, box_center[:-s, 0], np.nan)
                    bc_nb_y[s:, col] = np.where(ok, box_center[:-s, 1], np.nan)
            else:
                s = off
                if n > s:
                    ok = box_center_ok[s:] & ((timestamps[s:] - timestamps[:-s]) <= 1.0)
                    bc_nb_x[:-s, col] = np.where(ok, box_center[s:, 0], np.nan)
                    bc_nb_y[:-s, col] = np.where(ok, box_center[s:, 1], np.nan)
        bc_med_x = _row_nanmedian_fast(bc_nb_x, min_valid=2)
        bc_med_y = _row_nanmedian_fast(bc_nb_y, min_valid=2)
        bc_ok_med = box_center_ok & np.isfinite(bc_med_x) & np.isfinite(bc_med_y)
        bc_dev = np.where(
            bc_ok_med,
            np.hypot(
                np.where(bc_ok_med, box_center[:, 0] - bc_med_x, 0.0),
                np.where(bc_ok_med, box_center[:, 1] - bc_med_y, 0.0),
            ),
            0.0,
        )
        box_calm = box_center_ok & (
            bc_dev <= 0.25 * np.maximum(l_torso_p85 * s_ortho, 4.0) * dt_scale_med
        )

        for k, b_len in joint_bone_len.items():
            denom = np.maximum(b_len * s_ortho, 4.0)
            if k in (0, 1, 2, 3, 4, 11, 12):
                # Anchor head and hips on upper-body mid_sho (immune to hip spikes)
                rk_primary = xy[:, k, :] - anchor_upper
                valid_primary = anchor_upper_ok & np.isfinite(rk_primary).all(axis=1)
                bad_vel = _vel_spike_mask(
                    rk_primary, valid_primary, denom, scale_prev, scale_next
                )
                # Also check against calm box_center (catches simultaneous multi-joint spikes)
                if np.any(box_calm):
                    rk_box = rel_box_xy[:, k, :]
                    valid_box_k = box_calm & np.isfinite(rk_box).all(axis=1)
                    bad_vel = bad_vel | _vel_spike_mask(
                        rk_box, valid_box_k, denom, scale_prev, scale_next
                    )
            elif k in (5, 6):
                # Anchor shoulders on lower torso mid_hip (immune to shoulder spikes)
                rk_primary = rel_xy[:, k, :]
                valid_primary = anchor_ok & np.isfinite(rk_primary).all(axis=1)
                bad_vel = _vel_spike_mask(
                    rk_primary, valid_primary, denom, scale_prev, scale_next
                )
                if np.any(box_calm):
                    rk_box = rel_box_xy[:, k, :]
                    valid_box_k = box_calm & np.isfinite(rk_box).all(axis=1)
                    bad_vel = bad_vel | _vel_spike_mask(
                        rk_box, valid_box_k, denom, scale_prev, scale_next
                    )
            else:
                rk = rel_xy[:, k, :]
                valid_k = anchor_ok & np.isfinite(rk).all(axis=1)
                bad_vel = _vel_spike_mask(rk, valid_k, denom, scale_prev, scale_next)

            g_vel[:, k] = np.where(bad_vel, 0.10, 1.0)

    # L-R explicit swap & contralateral duplicate snap (shoulders, elbows, wrists, hips, knees, ankles)
    if n >= 2:
        cont = (dt_all > 0.0) & (dt_all <= 0.6)
        lr_specs: tuple[tuple[int, int, str], ...] = (
            (5, 6, "shoulder"),
            (7, 8, "uarm"),
            (9, 10, "farm"),
            (11, 12, "hip"),
            (13, 14, "thigh"),
            (15, 16, "shin"),
        )
        for l_idx, r_idx, bname in lr_specs:
            lb = np.maximum(priors[bname] * s_ortho[1:], 4.0)
            p_l0, p_l1 = xy[:-1, l_idx, :], xy[1:, l_idx, :]
            p_r0, p_r1 = xy[:-1, r_idx, :], xy[1:, r_idx, :]
            ok_lr = (
                cont
                & np.isfinite(p_l0).all(axis=1)
                & np.isfinite(p_l1).all(axis=1)
                & np.isfinite(p_r0).all(axis=1)
                & np.isfinite(p_r1).all(axis=1)
            )
            d_ll = np.hypot(p_l1[:, 0] - p_l0[:, 0], p_l1[:, 1] - p_l0[:, 1])
            d_rr = np.hypot(p_r1[:, 0] - p_r0[:, 0], p_r1[:, 1] - p_r0[:, 1])
            d_lr = np.hypot(p_l1[:, 0] - p_r0[:, 0], p_l1[:, 1] - p_r0[:, 1])
            d_rl = np.hypot(p_r1[:, 0] - p_l0[:, 0], p_r1[:, 1] - p_l0[:, 1])

            swap = (
                ok_lr
                & ((d_lr + d_rl) < 0.45 * (d_ll + d_rr))
                & (np.minimum(d_ll, d_rr) > 0.35 * lb)
            )
            # Do not penalize the clean recovery frame immediately after a 1-frame swap.
            if n >= 3:
                d_ll_skip = np.hypot(
                    xy[2:, l_idx, 0] - xy[:-2, l_idx, 0],
                    xy[2:, l_idx, 1] - xy[:-2, l_idx, 1],
                )
                d_rr_skip = np.hypot(
                    xy[2:, r_idx, 0] - xy[:-2, r_idx, 0],
                    xy[2:, r_idx, 1] - xy[:-2, r_idx, 1],
                )
                d_lr_skip = np.hypot(
                    xy[2:, l_idx, 0] - xy[:-2, r_idx, 0],
                    xy[2:, l_idx, 1] - xy[:-2, r_idx, 1],
                )
                d_rl_skip = np.hypot(
                    xy[2:, r_idx, 0] - xy[:-2, l_idx, 0],
                    xy[2:, r_idx, 1] - xy[:-2, l_idx, 1],
                )
                recovery = (
                    swap[:-1]
                    & swap[1:]
                    & ((d_ll_skip + d_rr_skip) < 0.75 * (d_lr_skip + d_rl_skip))
                )
                swap = swap.copy()
                swap[1:] = swap[1:] & ~recovery
            g_lr[1:, l_idx] = np.where(
                swap, np.minimum(g_lr[1:, l_idx], 0.25), g_lr[1:, l_idx]
            )
            g_lr[1:, r_idx] = np.where(
                swap, np.minimum(g_lr[1:, r_idx], 0.25), g_lr[1:, r_idx]
            )

            dup_l = ok_lr & (d_rr < 0.15 * lb) & (d_ll > 0.45 * lb) & (d_lr < 0.20 * lb)
            dup_r = ok_lr & (d_ll < 0.15 * lb) & (d_rr > 0.45 * lb) & (d_rl < 0.20 * lb)
            g_lr[1:, l_idx] = np.where(
                dup_l, np.minimum(g_lr[1:, l_idx], 0.15), g_lr[1:, l_idx]
            )
            g_lr[1:, r_idx] = np.where(
                dup_r, np.minimum(g_lr[1:, r_idx], 0.15), g_lr[1:, r_idx]
            )

    # Mask-free partner-limb & head steal check across all 17 joints
    if partner_xy is not None and partner_conf is not None:
        p_torso = (
            np.asarray(partner_torso_px, dtype=np.float64)
            if partner_torso_px is not None
            else np.full(n, l_torso_p85, dtype=np.float64)
        )
        steal_rad = np.maximum(
            12.0, 0.25 * np.where(np.isfinite(p_torso), p_torso, l_torso_p85)
        )
        partner_head_xy = partner_xy[:, 0:7, :]
        partner_head_ok = (partner_conf[:, 0:7] >= 0.50) & np.isfinite(
            partner_head_xy
        ).all(axis=2)
        partner_up_xy = partner_xy[:, 0:13, :]
        partner_up_ok = (partner_conf[:, 0:13] >= 0.50) & np.isfinite(
            partner_up_xy
        ).all(axis=2)
        partner_lb_xy = partner_xy[:, 13:17, :]
        partner_lb_ok = (partner_conf[:, 13:17] >= 0.50) & np.isfinite(
            partner_lb_xy
        ).all(axis=2)

        for k in range(17):
            pk = xy[:, k, :]
            b_len = joint_bone_len[k]
            step_norm = np.zeros(n, dtype=np.float64)
            if n >= 2:
                if k in (0, 1, 2, 3, 4, 11, 12):
                    rk_s = xy[:, k, :] - anchor_upper
                    anc_ok_s = anchor_upper_ok
                else:
                    rk_s = rel_xy[:, k, :]
                    anc_ok_s = anchor_ok
                dr = rk_s[1:] - rk_s[:-1]
                ok_s = (
                    anc_ok_s[1:]
                    & anc_ok_s[:-1]
                    & np.isfinite(dr).all(axis=1)
                    & (dt_all <= 1.0)
                )
                step_d = np.hypot(
                    np.where(ok_s, dr[:, 0], 0.0),
                    np.where(ok_s, dr[:, 1], 0.0),
                )
                step_norm[1:] = np.where(
                    ok_s,
                    step_d / np.maximum(b_len * s_ortho[1:], 4.0),
                    0.0,
                )
                # Catch steals occurring on frame 0 via forward step to frame 1
                if ok_s[0]:
                    step_norm[0] = float(
                        step_d[0] / max(b_len * float(s_ortho[0]), 4.0)
                    )
            if k < 5:
                p_pool_xy, p_pool_ok = partner_head_xy, partner_head_ok
                k_stretch = head_stretch[:, k]
            elif k < 13:
                p_pool_xy, p_pool_ok = partner_up_xy, partner_up_ok
                k_stretch = stretch_ratios[:, k]
            else:
                p_pool_xy, p_pool_ok = partner_lb_xy, partner_lb_ok
                k_stretch = stretch_ratios[:, k]

            d_to_partner = np.hypot(
                p_pool_xy[:, :, 0] - pk[:, None, 0],
                p_pool_xy[:, :, 1] - pk[:, None, 1],
            )
            d_to_partner = np.where(p_pool_ok, d_to_partner, np.inf)
            near_partner = np.min(d_to_partner, axis=1) < steal_rad
            stolen = near_partner & ((step_norm > 0.45) | (k_stretch > 1.35))
            g_steal[:, k] = np.where(stolen, 0.10, 1.0)

    # Pillar 5: Spatial-prior hallucination ("jitter ball") detector on kp_13..16
    g_jball = np.ones((n, 17), dtype=np.float64)
    if n >= 5:
        lb_xy = xy[:, 13:17, :]
        lb_finite = np.isfinite(lb_xy).all(axis=(1, 2))
        safe_lb = np.where(np.isfinite(lb_xy), lb_xy, 0.0)
        lb_mean = np.mean(safe_lb, axis=1)
        sq_spread = np.sum((safe_lb - lb_mean[:, None, :]) ** 2, axis=2)
        r_lb = np.sqrt(np.mean(sq_spread, axis=1)) / np.maximum(
            l_torso_p85 * s_ortho, 4.0
        )

        hip_ref = np.where(hip_valid[:, None], mid_hip, anchor)
        hip_ref_ok = np.isfinite(hip_ref).all(axis=1)
        safe_hip_ref = np.where(np.isfinite(hip_ref), hip_ref, 0.0)
        d_hip = np.mean(
            np.hypot(
                safe_lb[:, :, 0] - safe_hip_ref[:, None, 0],
                safe_lb[:, :, 1] - safe_hip_ref[:, None, 1],
            ),
            axis=1,
        ) / np.maximum(l_torso_p85 * s_ortho, 4.0)
        compact = lb_finite & hip_ref_ok & (r_lb < 0.28) & (d_hip < 0.55)

        span_5 = timestamps[4:] - timestamps[:-4]
        span_ok = np.zeros(n, dtype=bool)
        span_ok[2:-2] = (span_5 > 0.0) & (span_5 <= 2.0)

        torso_disp = np.full(n, np.inf, dtype=np.float64)
        anc_ok_5 = anchor_ok[4:] & anchor_ok[:-4]
        torso_disp[2:-2] = np.where(
            anc_ok_5,
            np.hypot(anchor[4:, 0] - anchor[:-4, 0], anchor[4:, 1] - anchor[:-4, 1])
            / np.maximum(l_torso_p85 * s_ortho[2:-2], 4.0),
            np.inf,
        )
        torso_still = torso_disp < 0.35

        box_y2 = boxes[:, 3]
        box_h = boxes[:, 3] - boxes[:, 1]
        box_ok = np.isfinite(box_y2) & np.isfinite(box_h) & (box_h > 1.0)

        for k in (13, 14, 15, 16):
            rk = rel_xy[:, k, :]
            dr = rk[1:] - rk[:-1]  # (n - 1, 2)
            dr_norm = np.hypot(dr[:, 0], dr[:, 1])  # (n - 1,)

            # 4 consecutive step vectors for center index t in [2, n - 3]
            dr0, dr1, dr2, dr3 = dr[:-3], dr[1:-2], dr[2:-1], dr[3:]
            l0, l1, l2, l3 = dr_norm[:-3], dr_norm[1:-2], dr_norm[2:-1], dr_norm[3:]
            s_5 = l0 + l1 + l2 + l3
            net_5 = np.hypot(rk[4:, 0] - rk[:-4, 0], rk[4:, 1] - rk[:-4, 1])
            tau_5 = s_5 / np.maximum(net_5, 1.0)

            def _cos(
                a: np.ndarray, b: np.ndarray, la: np.ndarray, lb_n: np.ndarray
            ) -> np.ndarray:
                denom_c = np.maximum(la * lb_n, 1e-8)
                dot = a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]
                return np.where((la > 1e-6) & (lb_n > 1e-6), dot / denom_c, 0.0)

            c_rev_mid = (
                _cos(dr0, dr1, l0, l1) + _cos(dr1, dr2, l1, l2) + _cos(dr2, dr3, l2, l3)
            ) / 3.0
            a_rel_mid = (0.25 * s_5) / np.maximum(
                joint_bone_len[k] * s_ortho[2:-2], 4.0
            )

            ok_5 = (
                span_ok[2:-2]
                & np.isfinite(s_5)
                & np.isfinite(net_5)
                & np.isfinite(c_rev_mid)
                & np.isfinite(a_rel_mid)
            )
            c_mid = conf[2:-2, k]
            osc_soft_mid = (
                ok_5 & (a_rel_mid > 0.15) & (tau_5 > 2.5) & (c_rev_mid < -0.15)
            )
            osc_hard_mid = (
                ok_5
                & (a_rel_mid > 0.25)
                & (tau_5 > 3.0)
                & (c_rev_mid < -0.25)
                & (torso_still[2:-2] | (c_mid < 0.70) | (a_rel_mid > 0.45))
            )

            near_bot = (
                box_ok
                & np.isfinite(xy[:, k, 1])
                & (xy[:, k, 1] >= box_y2 - 0.10 * box_h)
                & (conf[:, k] < 0.65)
            )

            osc_soft = np.zeros(n, dtype=bool)
            osc_hard = np.zeros(n, dtype=bool)
            a_rel = np.zeros(n, dtype=np.float64)
            osc_soft[2:-2] = osc_soft_mid
            osc_hard[2:-2] = osc_hard_mid
            a_rel[2:-2] = np.where(ok_5, a_rel_mid, 0.0)

            jball = osc_hard | (compact & (osc_soft | near_bot))
            soft_att = np.where((conf[:, k] >= 0.75) & (a_rel <= 0.45), 0.45, 0.20)
            g_jball[:, k] = np.where(jball, soft_att, 1.0)

    # Pillar 3: Directed kinematic hierarchy (root -> leaf, soft attenuation).
    # Executed AFTER Pillars 4 & 5 so velocity/L-R/steal/jball kills on proximal
    # joints (e.g. knees, elbows) properly attenuate orphan distal joints.
    g_hier = np.ones((n, 17), dtype=np.float64)
    c_eff = np.clip(
        conf * g_stretch * g_reach * g_vel * g_lr * g_steal * g_jball, 0.0, 1.0
    )
    hier_edges: tuple[tuple[int, int, float], ...] = (
        (5, 7, 0.50),
        (6, 8, 0.50),
        (7, 9, 0.40),
        (8, 10, 0.40),
        (11, 13, 0.45),
        (12, 14, 0.45),
        (13, 15, 0.35),
        (14, 16, 0.35),
    )
    for par, child, alpha_v in hier_edges:
        ramp = np.clip((c_eff[:, par] - 0.15) / 0.30, 0.0, 1.0)
        g_edge = alpha_v + (1.0 - alpha_v) * ramp
        g_hier[:, child] = g_edge
        c_eff[:, child] = np.clip(c_eff[:, child] * g_edge, 0.0, 1.0)

    g_kin = g_stretch * g_reach * g_hier * g_vel * g_lr * g_steal * g_jball
    g_kin = np.clip(np.where(np.isfinite(g_kin), g_kin, 1.0), 0.0, 1.0)
    return g_kin, {
        "g_stretch": g_stretch,
        "g_reach": g_reach,
        "g_hier": g_hier,
        "g_vel": g_vel,
        "g_lr": g_lr,
        "g_steal": g_steal,
        "g_jball": g_jball,
        "s_ortho": s_ortho,
    }


# ---------------------------------------------------------------------------
# Cue loaders & unified 3-tier scorer
# ---------------------------------------------------------------------------


def _load_npz_dict(obj: dict[str, Any] | Path | str | None) -> dict[str, Any] | None:
    """Normalize a cue dict or ``.npz`` path to an in-memory dict."""
    if obj is None:
        return None
    if isinstance(obj, (str, Path)):
        path = Path(obj)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    if isinstance(obj, dict):
        return obj
    return None


def _index_keyed_cues(cues: dict[str, Any]) -> dict[tuple[int, int], int]:
    """Build ``{(frame_idx, track_id): row_i}`` lookup from array-keyed cues."""
    if "frame_idx" not in cues or "track_id" not in cues:
        return {}
    f_arr = np.asarray(cues["frame_idx"], dtype=np.int64)
    t_arr = np.asarray(cues["track_id"], dtype=np.int64)
    return {(int(f), int(t)): i for i, (f, t) in enumerate(zip(f_arr, t_arr))}


def _match_rle_sigma_from_det_cache(
    det_cache_path: Path,
    tracks_df: pd.DataFrame | None,
) -> dict[tuple[int, int], np.ndarray]:
    """Match ``DetCache.rle_sigma`` to ``(frame_idx, track_id)`` via box IoU >= 0.5."""
    if tracks_df is None or tracks_df.empty or not det_cache_path.is_file():
        return {}
    with np.load(det_cache_path, allow_pickle=False) as data:
        if "rle_sigma" not in data.files:
            return {}
        frame_idx = data["frame_idx"].astype(np.int64)
        offsets = data["offsets"].astype(np.int64)
        det_boxes = data["boxes"].astype(np.float64)
        det_sigma = data["rle_sigma"].astype(np.float64)

    frame_to_pos = {int(f): i for i, f in enumerate(frame_idx)}
    matched: dict[tuple[int, int], np.ndarray] = {}
    need_cols = {"frame_idx", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}
    if not need_cols <= set(tracks_df.columns):
        return matched

    for row in tracks_df.itertuples(index=False):
        f_int = int(row.frame_idx)
        pos = frame_to_pos.get(f_int)
        if pos is None:
            continue
        s, e = int(offsets[pos]), int(offsets[pos + 1])
        if e <= s:
            continue
        cand = det_boxes[s:e]
        tb = np.array(
            [row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2], dtype=np.float64
        )
        if not np.isfinite(tb).all():
            continue
        ix1 = np.maximum(cand[:, 0], tb[0])
        iy1 = np.maximum(cand[:, 1], tb[1])
        ix2 = np.minimum(cand[:, 2], tb[2])
        iy2 = np.minimum(cand[:, 3], tb[3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area_c = np.maximum(0.0, cand[:, 2] - cand[:, 0]) * np.maximum(
            0.0, cand[:, 3] - cand[:, 1]
        )
        area_t = max(0.0, tb[2] - tb[0]) * max(0.0, tb[3] - tb[1])
        union = area_c + area_t - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        best = int(np.argmax(iou))
        if iou[best] >= 0.50:
            matched[(f_int, int(row.track_id))] = det_sigma[s + best]
    return matched


def score_pose_visibility(
    pose_df: pd.DataFrame,
    tracks_df: pd.DataFrame | None = None,
    *,
    image_size: tuple[int, int] | None = None,
    vitpose_cues: dict[str, Any] | Path | str | None = None,
    rle_sigma: dict[str, Any] | Path | str | None = None,
    depth_cues: dict[str, Any] | Path | str | None = None,
    mask_cues: dict[str, Any] | Path | str | None = None,
    promote_to_confidence: bool = False,
    vis_threshold: float = DEFAULT_VIS_THRESHOLD,
) -> pd.DataFrame:
    """Score per-keypoint visibility across all available tiers (T1 + T2 + T3).

    Preserves row order, finite coordinates, and existing columns. Adds:
    - ``visibility_score``: finite float in ``[0, 1]``
    - ``vis_state``: ``"visible"`` | ``"inferred"`` | ``"occluded"`` | ``"out_of_frame"``
    - ``raw_keypoint_confidence``: copy of input ``keypoint_confidence``

    Only overwrites ``keypoint_confidence`` when ``promote_to_confidence=True``
    (defaults to ``False`` so existing metric numbers remain unchanged).
    """
    out = pose_df.copy()
    if out.empty:
        out["visibility_score"] = pd.Series(dtype=float)
        out["vis_state"] = pd.Series(dtype=object)
        out["raw_keypoint_confidence"] = pd.Series(dtype=float)
        return out

    raw_conf_col = (
        out["raw_keypoint_confidence"].to_numpy(dtype=np.float64, copy=True)
        if "raw_keypoint_confidence" in out.columns
        else out["keypoint_confidence"].to_numpy(dtype=np.float64, copy=True)
    )
    in_conf_arr = out["keypoint_confidence"].to_numpy(dtype=np.float64, copy=True)
    clean_in_conf = np.where(
        np.isfinite(in_conf_arr), np.clip(in_conf_arr, 0.0, 1.0), 0.0
    )

    # Load optional cue sources gracefully
    vit_dict = _load_npz_dict(vitpose_cues)
    resolved_img_size = image_size
    if resolved_img_size is None and vit_dict is not None and "image_size" in vit_dict:
        sz = np.asarray(vit_dict["image_size"]).ravel()
        if sz.size >= 2 and int(sz[0]) > 0 and int(sz[1]) > 0:
            resolved_img_size = (int(sz[0]), int(sz[1]))

    # RLE sigma: accept DetCache .npz path, keyed dict, or {(f, t): (17, 2)} dict
    rle_lookup: dict[tuple[int, int], np.ndarray] = {}
    if isinstance(rle_sigma, (str, Path)):
        p_rle = Path(rle_sigma)
        rle_npz = _load_npz_dict(p_rle)
        if rle_npz is not None:
            if "offsets" in rle_npz and "rle_sigma" in rle_npz:
                rle_lookup = _match_rle_sigma_from_det_cache(p_rle, tracks_df)
            elif (
                "frame_idx" in rle_npz
                and "track_id" in rle_npz
                and "rle_sigma" in rle_npz
            ):
                for i, (f, t) in enumerate(
                    zip(rle_npz["frame_idx"], rle_npz["track_id"])
                ):
                    rle_lookup[(int(f), int(t))] = np.asarray(
                        rle_npz["rle_sigma"][i], dtype=np.float64
                    )
    elif isinstance(rle_sigma, dict):
        if (
            "frame_idx" in rle_sigma
            and "track_id" in rle_sigma
            and "rle_sigma" in rle_sigma
        ):
            for i, (f, t) in enumerate(
                zip(rle_sigma["frame_idx"], rle_sigma["track_id"])
            ):
                rle_lookup[(int(f), int(t))] = np.asarray(
                    rle_sigma["rle_sigma"][i], dtype=np.float64
                )
        else:
            for key, val in rle_sigma.items():
                if isinstance(key, tuple) and len(key) == 2:
                    rle_lookup[(int(key[0]), int(key[1]))] = np.asarray(
                        val, dtype=np.float64
                    )

    # Depth cues: accept depth_cache.npz path, {f: 2D map}, keyed dict, or {(f, t): (17,)}
    depth_dict: dict[str, Any] | None = None
    depth_pair_lookup: dict[tuple[int, int], np.ndarray] = {}
    if isinstance(depth_cues, (str, Path)):
        p_depth = Path(depth_cues)
        loaded_d = _load_npz_dict(p_depth)
        if loaded_d is not None:
            if "kp_depth_m" in loaded_d:
                depth_dict = loaded_d
            elif "depth_maps" in loaded_d:
                from gaze_analysis.depth_metric import extract_keypoint_depth_cues

                depth_dict = extract_keypoint_depth_cues(
                    p_depth, out, image_size=resolved_img_size
                )
    elif isinstance(depth_cues, dict):
        if "kp_depth_m" in depth_cues:
            depth_dict = depth_cues
        elif depth_cues:
            first_key = next(iter(depth_cues.keys()))
            first_val = depth_cues[first_key]
            if (
                isinstance(first_key, (int, np.integer))
                and np.asarray(first_val).ndim == 2
            ):
                from gaze_analysis.depth_metric import extract_keypoint_depth_cues

                depth_dict = extract_keypoint_depth_cues(
                    depth_cues, out, image_size=resolved_img_size
                )
            elif isinstance(first_key, tuple) and len(first_key) == 2:
                for key, val in depth_cues.items():
                    depth_pair_lookup[(int(key[0]), int(key[1]))] = np.asarray(
                        val, dtype=np.float64
                    )

    # Mask cues: accept .npz path, keyed dict, or raw {frame_idx: {track_id: 2D bool mask}}
    mask_dict: dict[str, Any] | None = None
    if isinstance(mask_cues, (str, Path)):
        mask_dict = _load_npz_dict(mask_cues)
    elif isinstance(mask_cues, dict):
        if "in_other_eroded" in mask_cues or "d_out_self_dil3" in mask_cues:
            mask_dict = mask_cues
        elif mask_cues:
            first_key = next(iter(mask_cues.keys()))
            if isinstance(first_key, (int, np.integer)) and isinstance(
                mask_cues[first_key], dict
            ):
                mask_dict = extract_keypoint_mask_cues(mask_cues, out)

    vit_idx = _index_keyed_cues(vit_dict) if vit_dict is not None else {}
    depth_idx = _index_keyed_cues(depth_dict) if depth_dict is not None else {}
    mask_idx = _index_keyed_cues(mask_dict) if mask_dict is not None else {}

    # Prepare vectorized tracks bbox arrays
    tr_f_arr: np.ndarray | None = None
    tr_t_arr: np.ndarray | None = None
    tr_box_arr: np.ndarray | None = None
    if tracks_df is not None and not tracks_df.empty:
        req = {"frame_idx", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}
        if req <= set(tracks_df.columns):
            tr_f_arr = tracks_df["frame_idx"].to_numpy(dtype=np.int64)
            tr_t_arr = tracks_df["track_id"].to_numpy(dtype=np.int64)
            tr_box_arr = tracks_df[
                ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
            ].to_numpy(dtype=np.float64)

    # Pack pose rows into per-track time-ordered (T, 17, ...) arrays (vectorized)
    n_rows = len(out)
    vis_scores_out = clean_in_conf.copy()
    oob_out = np.zeros(n_rows, dtype=bool)

    frame_arr = out["frame_idx"].to_numpy(dtype=np.int64)
    ts_arr = (
        out["timestamp_s"].to_numpy(dtype=np.float64)
        if "timestamp_s" in out.columns
        else frame_arr.astype(np.float64) * 0.2
    )
    track_arr = out["track_id"].to_numpy(dtype=np.int64)
    is_child_label = (
        (out["track_label"].astype(str).str.lower() == "child").to_numpy(dtype=bool)
        if "track_label" in out.columns
        else np.zeros(n_rows, dtype=bool)
    )
    kp_mapped = out["keypoint_name"].map(_KP_NAME_TO_IDX).to_numpy()
    kp_arr = np.where(pd.isna(kp_mapped), -1, kp_mapped).astype(np.int64)
    x_arr = out["x_m"].to_numpy(dtype=np.float64)
    y_arr = out["y_m"].to_numpy(dtype=np.float64)

    def _map_frames_to_rows(
        query_frames: np.ndarray,
        uniq_f_sorted: np.ndarray,
        rank_of_uniq: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(hit_mask, target_rows)`` for ``query_frames`` via searchsorted."""
        n_q = len(query_frames)
        if n_q == 0 or len(uniq_f_sorted) == 0:
            return np.zeros(n_q, dtype=bool), np.zeros(n_q, dtype=np.int64)
        pos = np.searchsorted(uniq_f_sorted, query_frames)
        pos_safe = np.minimum(pos, len(uniq_f_sorted) - 1)
        hit = (pos < len(uniq_f_sorted)) & (uniq_f_sorted[pos_safe] == query_frames)
        rows = np.where(hit, rank_of_uniq[pos_safe], -1)
        return hit, rows

    # First pass: collect per-track structured tensors
    track_data: dict[int, dict[str, Any]] = {}
    unique_tracks = np.unique(track_arr)
    for tid_val in unique_tracks:
        tid = int(tid_val)
        t_pos = np.flatnonzero(track_arr == tid)
        f_sub = frame_arr[t_pos]
        ts_sub = ts_arr[t_pos]
        k_sub = kp_arr[t_pos]

        # Unique frames ordered by (first_timestamp_s, frame_idx)
        uniq_f_sorted, first_pos, inv_f = np.unique(
            f_sub, return_index=True, return_inverse=True
        )
        first_ts = ts_sub[first_pos]
        frame_order = np.lexsort((uniq_f_sorted, first_ts))
        ordered_frames_arr = uniq_f_sorted[frame_order]
        timestamps = first_ts[frame_order].astype(np.float64, copy=False)
        n_t = len(ordered_frames_arr)

        rank_of_uniq = np.empty(n_t, dtype=np.int64)
        rank_of_uniq[frame_order] = np.arange(n_t, dtype=np.int64)
        row_for_sub = rank_of_uniq[inv_f]

        xy = np.full((n_t, 17, 2), np.nan, dtype=np.float64)
        c_yolo = np.zeros((n_t, 17), dtype=np.float64)
        row_map = np.full((n_t, 17), -1, dtype=np.int64)
        boxes = np.full((n_t, 4), np.nan, dtype=np.float64)

        valid_k = (k_sub >= 0) & (k_sub < 17)
        if np.any(valid_k):
            r_v = row_for_sub[valid_k]
            k_v = k_sub[valid_k]
            p_v = t_pos[valid_k]
            xy[r_v, k_v, 0] = x_arr[p_v]
            xy[r_v, k_v, 1] = y_arr[p_v]
            c_yolo[r_v, k_v] = clean_in_conf[p_v]
            row_map[r_v, k_v] = p_v

        if tr_f_arr is not None and tr_t_arr is not None and tr_box_arr is not None:
            tr_mask = tr_t_arr == tid
            if np.any(tr_mask):
                hit, dst_rows = _map_frames_to_rows(
                    tr_f_arr[tr_mask], uniq_f_sorted, rank_of_uniq
                )
                if np.any(hit):
                    boxes[dst_rows[hit]] = tr_box_arr[tr_mask][hit]

        # Assemble per-track aligned cue arrays (vectorized)
        vit_peak = np.full((n_t, 17), np.nan, dtype=np.float64)
        hess_curv = np.full((n_t, 17), np.nan, dtype=np.float64)
        mass_5x5 = np.full((n_t, 17), np.nan, dtype=np.float64)
        second_peak = np.full((n_t, 17), np.nan, dtype=np.float64)
        entropy_relu = np.full((n_t, 17), np.nan, dtype=np.float64)
        hm_border = np.full((n_t, 17), np.nan, dtype=np.float64)
        d_yv = np.full((n_t, 17), np.nan, dtype=np.float64)

        if vit_dict is not None and vit_idx:
            vf = np.asarray(vit_dict["frame_idx"], dtype=np.int64)
            vt = np.asarray(vit_dict["track_id"], dtype=np.int64)
            v_sel = np.flatnonzero(vt == tid)
            if v_sel.size > 0:
                hit, dst_rows = _map_frames_to_rows(
                    vf[v_sel], uniq_f_sorted, rank_of_uniq
                )
                if np.any(hit):
                    src_i = v_sel[hit]
                    dst_i = dst_rows[hit]
                    if "vit_peak" in vit_dict:
                        vit_peak[dst_i] = vit_dict["vit_peak"][src_i]
                    if "hess_curv" in vit_dict:
                        hess_curv[dst_i] = vit_dict["hess_curv"][src_i]
                    if "mass_5x5" in vit_dict:
                        mass_5x5[dst_i] = vit_dict["mass_5x5"][src_i]
                    if "second_peak_ratio" in vit_dict:
                        second_peak[dst_i] = vit_dict["second_peak_ratio"][src_i]
                    if "entropy_relu" in vit_dict:
                        entropy_relu[dst_i] = vit_dict["entropy_relu"][src_i]
                    if "hm_border_dist" in vit_dict:
                        hm_border[dst_i] = vit_dict["hm_border_dist"][src_i]
                    if "d_yv" in vit_dict:
                        d_yv[dst_i] = vit_dict["d_yv"][src_i]

        rle_arr = np.full((n_t, 17, 2), np.nan, dtype=np.float64)
        has_rle = False
        if rle_lookup:
            for r_i, f_v in enumerate(ordered_frames_arr.tolist()):
                sig = rle_lookup.get((f_v, tid))
                if sig is not None and sig.shape == (17, 2):
                    rle_arr[r_i] = sig
                    has_rle = True

        kp_depth = np.full((n_t, 17), np.nan, dtype=np.float64)
        z_ref_pre = np.full(n_t, np.nan, dtype=np.float64)
        has_depth = False
        has_z_ref_pre = False
        if depth_dict is not None and depth_idx:
            df_f = np.asarray(depth_dict["frame_idx"], dtype=np.int64)
            df_t = np.asarray(depth_dict["track_id"], dtype=np.int64)
            d_sel = np.flatnonzero(df_t == tid)
            if d_sel.size > 0:
                hit, dst_rows = _map_frames_to_rows(
                    df_f[d_sel], uniq_f_sorted, rank_of_uniq
                )
                if np.any(hit):
                    src_i = d_sel[hit]
                    dst_i = dst_rows[hit]
                    kp_depth[dst_i] = depth_dict["kp_depth_m"][src_i]
                    has_depth = True
                    if "z_ref_m" in depth_dict:
                        z_ref_pre[dst_i] = np.asarray(
                            depth_dict["z_ref_m"][src_i], dtype=np.float64
                        )
                        has_z_ref_pre = True
        elif depth_pair_lookup:
            for r_i, f_v in enumerate(ordered_frames_arr.tolist()):
                z_vec = depth_pair_lookup.get((f_v, tid))
                if z_vec is not None:
                    kp_depth[r_i] = z_vec
                    has_depth = True

        in_other = np.zeros((n_t, 17), dtype=bool)
        d_out_self = np.full((n_t, 17), np.nan, dtype=np.float64)
        has_mask = False
        if mask_dict is not None and mask_idx:
            mf = np.asarray(mask_dict["frame_idx"], dtype=np.int64)
            mt = np.asarray(mask_dict["track_id"], dtype=np.int64)
            m_sel = np.flatnonzero(mt == tid)
            if m_sel.size > 0:
                hit, dst_rows = _map_frames_to_rows(
                    mf[m_sel], uniq_f_sorted, rank_of_uniq
                )
                if np.any(hit):
                    src_i = m_sel[hit]
                    dst_i = dst_rows[hit]
                    if "in_other_eroded" in mask_dict:
                        in_other[dst_i] = mask_dict["in_other_eroded"][src_i]
                    if "d_out_self_dil3" in mask_dict:
                        d_out_self[dst_i] = mask_dict["d_out_self_dil3"][src_i]
                    has_mask = True

        # Tier-1 scale for disagreement / RLE normalization
        bw = boxes[:, 2] - boxes[:, 0]
        bh = boxes[:, 3] - boxes[:, 1]
        box_scale_1d = np.where(
            np.isfinite(bw) & np.isfinite(bh) & (bw > 0) & (bh > 0),
            np.maximum(bw, bh),
            100.0,
        )
        box_scale = np.broadcast_to(box_scale_1d[:, None], (n_t, 17))

        # Consensus peak: min(c_yolo, clamp01(vit_peak)) where vit_peak present
        has_vit = np.isfinite(vit_peak)
        c_vit_clamped = np.where(has_vit, np.clip(vit_peak, 0.0, 1.0), c_yolo)
        base_peak = np.where(has_vit, np.minimum(c_yolo, c_vit_clamped), c_yolo)

        w_hm = compute_heatmap_uncertainty_weight(
            hess_curv=hess_curv,
            second_peak_ratio=second_peak,
            mass_5x5=mass_5x5,
            hm_border_dist=hm_border,
            entropy_relu=entropy_relu if not np.any(np.isfinite(mass_5x5)) else None,
            shape=(n_t, 17),
        )
        w_dyv = compute_disagreement_weight(d_yv, box_scale)
        w_rle = compute_rle_sigma_weight(rle_arr if has_rle else None, box_scale)
        w_edge, oob_t = compute_frame_edge_weight(xy, resolved_img_size)
        w_box = compute_bbox_containment_weight(xy, boxes)

        # Tier 2: Depth occlusion (sharp unimodal ViTPose limbs get relaxed
        # foreground tolerance so seated side-profile legs aren't falsely erased)
        w_depth = (
            compute_depth_weight(
                kp_depth,
                timestamps=timestamps,
                conf=base_peak,
                z_ref_m=z_ref_pre if has_z_ref_pre else None,
                heatmap_weight=w_hm if np.any(has_vit) else None,
                vit_peak=vit_peak if np.any(has_vit) else None,
            )
            if has_depth
            else np.ones((n_t, 17), dtype=np.float64)
        )

        # Tier 3: SAM 2.1 mask containment
        w_mask = (
            compute_mask_weight(
                in_other,
                d_out_self,
                c_vit=c_vit_clamped,
                shape=(n_t, 17),
            )
            if has_mask
            else np.ones((n_t, 17), dtype=np.float64)
        )

        c_pre = np.clip(
            base_peak * w_hm * w_dyv * w_rle * w_edge * w_box * w_depth * w_mask,
            0.0,
            1.0,
        )

        is_child = bool(is_child_label[t_pos].any()) or (tid == 1)

        # Precompute torso length per frame for partner-steal check
        _, l_torso_p85 = compute_orthogonal_upper_scale(xy, c_pre, boxes, timestamps)

        track_data[tid] = {
            "ordered_frames_arr": ordered_frames_arr,
            "uniq_f_sorted": uniq_f_sorted,
            "rank_of_uniq": rank_of_uniq,
            "timestamps": timestamps,
            "xy": xy,
            "boxes": boxes,
            "c_pre": c_pre,
            "oob": oob_t,
            "row_map": row_map,
            "is_child": is_child,
            "l_torso_p85": l_torso_p85,
        }

    # Second pass: run 5-pillar kinematic gate (with partner alignment when 2+ tracks exist)
    tids_all = list(track_data.keys())
    for tid in tids_all:
        td = track_data[tid]
        n_t = len(td["ordered_frames_arr"])
        partner_xy: np.ndarray | None = None
        partner_conf: np.ndarray | None = None
        partner_torso: np.ndarray | None = None
        other_tids = [o for o in tids_all if o != tid]
        if other_tids:
            otid = other_tids[0]
            otd = track_data[otid]
            hit, o_rows = _map_frames_to_rows(
                td["ordered_frames_arr"],
                otd["uniq_f_sorted"],
                otd["rank_of_uniq"],
            )
            if np.any(hit):
                p_xy = np.full((n_t, 17, 2), np.nan, dtype=np.float64)
                p_cf = np.zeros((n_t, 17), dtype=np.float64)
                p_xy[hit] = otd["xy"][o_rows[hit]]
                p_cf[hit] = otd["c_pre"][o_rows[hit]]
                partner_xy = p_xy
                partner_conf = p_cf
                partner_torso = np.full(n_t, otd["l_torso_p85"], dtype=np.float64)

        g_kin, _ = compute_kinematic_gate(
            td["xy"],
            td["c_pre"],
            td["timestamps"],
            td["boxes"],
            is_child=td["is_child"],
            partner_xy=partner_xy,
            partner_conf=partner_conf,
            partner_torso_px=partner_torso,
        )
        vis_final = np.clip(td["c_pre"] * g_kin, 0.0, 1.0)
        vis_final = np.where(np.isfinite(vis_final), vis_final, 0.0)

        rm = td["row_map"]
        valid_entries = rm >= 0
        out_indices = rm[valid_entries]
        vis_scores_out[out_indices] = vis_final[valid_entries]
        oob_out[out_indices] = td["oob"][valid_entries]

    # Assign vis_state
    if "interpolated" in out.columns:
        interp_mask = out["interpolated"].fillna(False).astype(bool).to_numpy()
    else:
        interp_mask = np.zeros(n_rows, dtype=bool)

    vis_state = np.where(
        oob_out,
        "out_of_frame",
        np.where(
            interp_mask,
            "inferred",
            np.where(vis_scores_out >= float(vis_threshold), "visible", "occluded"),
        ),
    )

    out["raw_keypoint_confidence"] = np.where(
        np.isfinite(raw_conf_col), np.clip(raw_conf_col, 0.0, 1.0), 0.0
    )
    out["visibility_score"] = np.clip(vis_scores_out, 0.0, 1.0)
    out["vis_state"] = vis_state
    if promote_to_confidence:
        out["keypoint_confidence"] = out["visibility_score"].to_numpy(copy=True)
    return out


# ---------------------------------------------------------------------------
# CLI: python -m video_inference.visibility
# ---------------------------------------------------------------------------


def _parse_image_size(raw: str | None) -> tuple[int, int] | None:
    """Parse ``WxH`` (or ``W,H``) image size text into ``(width, height)``."""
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
    """Build CLI parser for ``python -m video_inference.visibility``."""
    parser = argparse.ArgumentParser(
        prog="video-score-visibility",
        description="Compute calibrated multi-cue per-keypoint visibility scores.",
    )
    parser.add_argument("--camera-dir", type=Path, required=True)
    parser.add_argument("--pose-input", default="pose_3d_refined.csv")
    parser.add_argument("--tracks-input", default="tracks_2d_filtered.csv")
    parser.add_argument(
        "--pose-output",
        "--output",
        dest="pose_output",
        default="pose_3d_vis.csv",
        help="Output CSV path (relative to --camera-dir or absolute).",
    )
    parser.add_argument(
        "--vitpose-cues",
        "--visibility-cues",
        dest="vitpose_cues",
        default="intermediate/visibility_cues.npz",
        help="Optional ViTPose heatmap cues sidecar (relative to camera-dir or absolute).",
    )
    parser.add_argument(
        "--det-cache",
        default="intermediate/detections.npz",
        help="Optional detections.npz for YOLO26 RLE sigma cues.",
    )
    parser.add_argument(
        "--depth-cache",
        default="intermediate/depth_cache.npz",
        help="Optional DA3 depth_cache.npz for Tier-2 depth occlusion cues.",
    )
    parser.add_argument(
        "--mask-cues",
        default=None,
        help="Optional SAM 2.1 mask cues sidecar .npz for Tier-3 mask gating.",
    )
    parser.add_argument(
        "--image-size",
        default=None,
        help="Optional frame size as WxH (e.g. 960x540); falls back to frames/ when omitted.",
    )
    parser.add_argument(
        "--promote-to-confidence",
        action="store_true",
        default=False,
        help="Overwrite keypoint_confidence with visibility_score (keeps raw_keypoint_confidence).",
    )
    return parser


def _resolve_path(camera_dir: Path, raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (camera_dir / p)


def _resolve_optional_path(camera_dir: Path, raw: str | None) -> Path | None:
    if not raw:
        return None
    p = _resolve_path(camera_dir, raw)
    return p if p.is_file() else None


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for multi-cue visibility scoring."""
    from gaze_analysis.config import frame_image_size

    args = build_arg_parser().parse_args(argv)
    camera_dir = Path(args.camera_dir)
    pose_df = pd.read_csv(_resolve_path(camera_dir, args.pose_input))
    tracks_path = _resolve_path(camera_dir, args.tracks_input)
    tracks_df = pd.read_csv(tracks_path) if tracks_path.is_file() else None

    img_size = _parse_image_size(args.image_size)
    if img_size is None and (camera_dir / "frames").is_dir():
        img_size = frame_image_size(camera_dir, (0, 0))
        if img_size == (0, 0):
            img_size = None

    vit_path = _resolve_optional_path(camera_dir, args.vitpose_cues)
    det_path = _resolve_optional_path(camera_dir, args.det_cache)
    depth_path = _resolve_optional_path(camera_dir, args.depth_cache)
    mask_path = _resolve_optional_path(camera_dir, args.mask_cues)

    scored = score_pose_visibility(
        pose_df,
        tracks_df,
        image_size=img_size,
        vitpose_cues=vit_path,
        rle_sigma=det_path,
        depth_cues=depth_path,
        mask_cues=mask_path,
        promote_to_confidence=args.promote_to_confidence,
    )
    out_path = _resolve_path(camera_dir, args.pose_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_path, index=False)

    vis_share = (
        float((scored["vis_state"] == "visible").mean()) if not scored.empty else 0.0
    )
    occ_share = (
        float((scored["vis_state"] == "occluded").mean()) if not scored.empty else 0.0
    )
    oof_share = (
        float((scored["vis_state"] == "out_of_frame").mean())
        if not scored.empty
        else 0.0
    )
    print(
        f"[visibility] {camera_dir.name}: wrote {out_path} ({len(scored)} rows; "
        f"visible={vis_share:.0%}, occluded={occ_share:.0%}, out_of_frame={oof_share:.0%})"
    )


if __name__ == "__main__":
    main()

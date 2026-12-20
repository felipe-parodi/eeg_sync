"""3D metric depth estimation (DA3METRIC-LARGE) and depth-gated gaze helpers.

Loads ``depth-anything/DA3METRIC-LARGE`` 1:1 into native
``transformers.DepthAnythingForDepthEstimation`` (zero extra dependencies; all
402 depth weights map cleanly) using DA3's canonical metric formula
``Z = (f / 300) * exp(raw)``, plus 3D metric torso distance
(:func:`compute_torso_distance_3d`) and partner-gaze depth gating
(:func:`depth_gate_partner_gaze`, default ``delta_z_m=0.20``).
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DA3_MODEL = "depth-anything/DA3METRIC-LARGE"
DEFAULT_DA3_INPUT_SIZE: tuple[int, int] = (504, 280)  # (width, height) = 36x20 patches
DEFAULT_HFOV_DEG = 86.0
DEFAULT_DEPTH_GATE_DELTA_Z_M = 0.20
DEFAULT_DA3_STRIDE = 2
TORSO_KP_INDICES: tuple[int, ...] = (5, 6, 11, 12)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# Auxiliary sky-head keys in DA3METRIC-LARGE not used by depth estimation.
_DA3_IGNORED_PREFIXES = ("model.head.scratch.sky_output_conv2.",)
# Unused HF parameters in DepthAnythingForDepthEstimation inference.
_HF_ALLOWED_MISSING = frozenset(
    {
        "backbone.embeddings.mask_token",
        "neck.fusion_stage.layers.0.residual_layer1.convolution1.weight",
        "neck.fusion_stage.layers.0.residual_layer1.convolution1.bias",
        "neck.fusion_stage.layers.0.residual_layer1.convolution2.weight",
        "neck.fusion_stage.layers.0.residual_layer1.convolution2.bias",
    }
)


@dataclass(frozen=True)
class TorsoDistance3D:
    """Metric 3D torso separation between parent and child in one frame.

    Attributes:
        distance_m: 3D Euclidean torso distance in meters (``nan`` if invalid).
        parent_xyz_m: Parent 3D torso coordinates ``(X, Y, Z)`` in meters.
        child_xyz_m: Child 3D torso coordinates ``(X, Y, Z)`` in meters.
        parent_z_m: Parent torso depth ``Z`` in meters.
        child_z_m: Child torso depth ``Z`` in meters.
        delta_z_m: Absolute depth separation ``|Z_parent - Z_child|`` in meters.
    """

    distance_m: float
    parent_xyz_m: tuple[float, float, float]
    child_xyz_m: tuple[float, float, float]
    parent_z_m: float
    child_z_m: float
    delta_z_m: float


def focal_px_from_hfov(width_px: float, hfov_deg: float = DEFAULT_HFOV_DEG) -> float:
    """Compute horizontal pinhole focal length in pixels from image width and HFOV."""
    if width_px <= 0 or not (0.0 < hfov_deg < 180.0):
        raise ValueError(
            f"Expected width_px > 0 and 0 < hfov_deg < 180, got {width_px}, {hfov_deg}."
        )
    return float(0.5 * width_px / math.tan(math.radians(hfov_deg) * 0.5))


def raw_to_metric_depth(
    raw_depth: np.ndarray,
    focal_px: float,
    *,
    scale_factor: float = 1.0,
    clip_raw: tuple[float, float] = (-10.0, 10.0),
) -> np.ndarray:
    """Convert DA3METRIC-LARGE raw log-depth to metric meters: ``Z = (f/300) * exp(raw)``.

    Args:
        raw_depth: Unclipped raw head prediction array.
        focal_px: Focal length in pixels at the DA3 input width (e.g. ``504``).
        scale_factor: Optional camera calibration multiplier (e.g. GoPro wide-angle
            scale factor).
        clip_raw: Safety clamp on ``raw_depth`` before ``exp`` to avoid overflow.

    Returns:
        Metric depth map in meters (float32).
    """
    raw = np.clip(np.asarray(raw_depth, dtype=np.float32), clip_raw[0], clip_raw[1])
    coeff = float(scale_factor) * (float(focal_px) / 300.0)
    return (coeff * np.exp(raw)).astype(np.float32)


def _erode_binary_mask(mask: np.ndarray, erode_px: int) -> np.ndarray:
    """Erode a 2D boolean mask by ``erode_px`` pixels, keeping raw mask if empty."""
    m = np.asarray(mask, dtype=bool)
    radius = int(erode_px)
    if m.ndim != 2 or radius <= 0 or not m.any():
        return m
    from scipy.ndimage import binary_erosion

    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    struct = (xx * xx + yy * yy) <= (radius * radius)
    eroded = binary_erosion(m, structure=struct, border_value=1)
    return eroded if eroded.any() else m


def _prepare_person_mask(
    mask: np.ndarray | None,
    img_h: int,
    img_w: int,
    erode_px: int,
) -> np.ndarray | None:
    """Validate, resize if needed, and erode a person mask; return ``None`` if empty."""
    if mask is None:
        return None
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D person mask (H, W), got shape {m.shape}.")
    if not m.any():
        return None
    if m.shape != (img_h, img_w):
        import cv2

        m = (
            cv2.resize(
                m.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        if not m.any():
            return None
    return _erode_binary_mask(m, erode_px)


def sample_depth_patch(
    depth_map: np.ndarray,
    x_px: float,
    y_px: float,
    *,
    radius_px: int = 4,
    mask: np.ndarray | None = None,
) -> float:
    """Sample robust median positive depth in a square patch around ``(x_px, y_px)``.

    When ``mask`` is provided (2D boolean array matching ``depth_map``), only
    pixels inside ``mask`` contribute to the patch median.
    """
    dmap = np.asarray(depth_map, dtype=np.float32)
    if (
        dmap.ndim != 2
        or dmap.size == 0
        or not (math.isfinite(x_px) and math.isfinite(y_px))
    ):
        return float("nan")
    img_h, img_w = dmap.shape
    cx = int(np.clip(round(float(x_px)), 0, img_w - 1))
    cy = int(np.clip(round(float(y_px)), 0, img_h - 1))
    rad = max(0, int(radius_px))
    y0, y1 = max(0, cy - rad), min(img_h, cy + rad + 1)
    x0, x1 = max(0, cx - rad), min(img_w, cx + rad + 1)
    patch = dmap[y0:y1, x0:x1]
    keep = np.isfinite(patch) & (patch > 0.0)
    if mask is not None:
        m_arr = np.asarray(mask, dtype=bool)
        keep = keep & m_arr[y0:y1, x0:x1]
    valid = patch[keep]
    if valid.size == 0:
        return float("nan")
    return float(np.median(valid))


def backproject_pixel_3d(
    x_px: float,
    y_px: float,
    z_m: float,
    *,
    fx: float,
    cx: float,
    cy: float,
    fy: float | None = None,
) -> tuple[float, float, float]:
    """Back-project pixel ``(x_px, y_px)`` with depth ``z_m`` into camera 3D meters."""
    if not (
        math.isfinite(x_px) and math.isfinite(y_px) and math.isfinite(z_m) and z_m > 0.0
    ):
        return (float("nan"), float("nan"), float("nan"))
    fy_val = float(fx if fy is None else fy)
    x_m = (float(x_px) - float(cx)) * float(z_m) / float(fx)
    y_m = (float(y_px) - float(cy)) * float(z_m) / fy_val
    return (float(x_m), float(y_m), float(z_m))


def _torso_point_and_depth(
    depth_map: np.ndarray,
    kps: np.ndarray | None,
    box: Sequence[float] | None,
    *,
    kp_conf_thr: float,
    patch_radius_px: int,
    person_mask: np.ndarray | None = None,
    erode_px: int = 2,
) -> tuple[float, float, float]:
    """Return ``(u_px, v_px, z_m)`` for one person's torso.

    When a non-empty ``person_mask`` is provided, erodes it by ``erode_px``
    (falling back to the raw mask if erosion empties it), samples depth only at
    confident torso keypoints that lie inside the eroded mask (intersecting each
    sampling patch with the eroded mask), and falls back to the median depth of
    the eroded mask's vertical torso band (``y_min + 0.15*h`` to
    ``y_min + 0.65*h``) if no torso keypoint lands inside the mask. Falls back
    to unmasked sampling only when ``person_mask`` is absent or empty.
    """
    img_h, img_w = depth_map.shape[:2]
    eroded = _prepare_person_mask(person_mask, img_h, img_w, erode_px)

    all_pts: list[tuple[float, float]] = []
    zs: list[float] = []
    if kps is not None:
        arr = np.asarray(kps, dtype=np.float64).reshape(-1, 3)
        for k in TORSO_KP_INDICES:
            if (
                k < len(arr)
                and np.isfinite(arr[k, :2]).all()
                and arr[k, 2] >= kp_conf_thr
            ):
                px, py = float(arr[k, 0]), float(arr[k, 1])
                all_pts.append((px, py))
                if eroded is not None:
                    ix, iy = int(round(px)), int(round(py))
                    if not (0 <= ix < img_w and 0 <= iy < img_h and eroded[iy, ix]):
                        continue
                    z_val = sample_depth_patch(
                        depth_map,
                        px,
                        py,
                        radius_px=patch_radius_px,
                        mask=eroded,
                    )
                else:
                    z_val = sample_depth_patch(
                        depth_map, px, py, radius_px=patch_radius_px
                    )
                if math.isfinite(z_val):
                    zs.append(z_val)

    if eroded is not None:
        if zs:
            u_px = float(np.mean([p[0] for p in all_pts]))
            v_px = float(np.mean([p[1] for p in all_pts]))
            return u_px, v_px, float(np.median(zs))

        # No torso keypoint yielded valid masked depth -> vertical torso band of eroded mask.
        ys_m, xs_m = np.nonzero(eroded)
        y_min = int(ys_m.min())
        y_max = int(ys_m.max())
        h_m = float(y_max - y_min + 1)
        y_lo = y_min + 0.15 * h_m
        y_hi = y_min + 0.65 * h_m
        in_band = (ys_m >= y_lo) & (ys_m <= y_hi)
        band_ys = ys_m[in_band] if in_band.any() else ys_m
        band_xs = xs_m[in_band] if in_band.any() else xs_m
        band_vals = depth_map[band_ys, band_xs]
        valid_band = band_vals[np.isfinite(band_vals) & (band_vals > 0.0)]
        if valid_band.size == 0:
            all_vals = depth_map[ys_m, xs_m]
            valid_band = all_vals[np.isfinite(all_vals) & (all_vals > 0.0)]

        if all_pts:
            u_px = float(np.mean([p[0] for p in all_pts]))
            v_px = float(np.mean([p[1] for p in all_pts]))
        elif (
            box is not None
            and len(box) == 4
            and all(math.isfinite(float(v)) for v in box)
        ):
            x1, y1, x2, y2 = (float(v) for v in box)
            u_px = 0.5 * (x1 + x2)
            v_px = y1 + 0.45 * (y2 - y1)
        else:
            u_px = float(np.mean(band_xs))
            v_px = float(np.mean(band_ys))

        z_m = float(np.median(valid_band)) if valid_band.size > 0 else float("nan")
        return u_px, v_px, z_m

    if all_pts:
        u_px = float(np.mean([p[0] for p in all_pts]))
        v_px = float(np.mean([p[1] for p in all_pts]))
        z_m = (
            float(np.median(zs))
            if zs
            else sample_depth_patch(depth_map, u_px, v_px, radius_px=patch_radius_px)
        )
        return u_px, v_px, z_m

    if box is not None and len(box) == 4 and all(math.isfinite(float(v)) for v in box):
        x1, y1, x2, y2 = (float(v) for v in box)
        u_px = 0.5 * (x1 + x2)
        v_px = y1 + 0.45 * (y2 - y1)
        z_m = sample_depth_patch(depth_map, u_px, v_px, radius_px=patch_radius_px)
        return u_px, v_px, z_m

    return float("nan"), float("nan"), float("nan")


def compute_torso_distance_3d(
    depth_map: np.ndarray,
    parent_kps: np.ndarray | None,
    child_kps: np.ndarray | None,
    *,
    parent_box: Sequence[float] | None = None,
    child_box: Sequence[float] | None = None,
    parent_mask: np.ndarray | None = None,
    child_mask: np.ndarray | None = None,
    erode_px: int = 2,
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
    hfov_deg: float = DEFAULT_HFOV_DEG,
    kp_conf_thr: float = 0.25,
    patch_radius_px: int = 4,
) -> TorsoDistance3D:
    """Compute metric 3D torso-to-torso distance (meters) from a metric depth map.

    Samples robust median depth across confident COCO torso keypoints
    (shoulders 5/6, hips 11/12; falls back to body-box center), back-projects
    both torsos with pinhole intrinsics, and computes 3D Euclidean distance.
    When ``parent_mask`` / ``child_mask`` are provided, depth sampling is
    restricted to the eroded binary person mask (with a vertical torso-band
    fallback when all torso keypoints lie behind an occluder).

    Args:
        depth_map: 2D metric depth map ``(H, W)`` in meters.
        parent_kps: Parent ``(17, 3)`` keypoints ``(x, y, conf)`` in ``depth_map``
            pixel coordinates, or ``None``.
        child_kps: Child ``(17, 3)`` keypoints ``(x, y, conf)``, or ``None``.
        parent_box: Optional fallback ``(x1, y1, x2, y2)`` box for parent.
        child_box: Optional fallback ``(x1, y1, x2, y2)`` box for child.
        parent_mask: Optional 2D boolean/binary SAM mask for parent.
        child_mask: Optional 2D boolean/binary SAM mask for child.
        erode_px: Erosion radius in pixels applied to non-empty masks before
            sampling depth (default ``2``; ``0`` disables erosion).
        fx: Horizontal focal length in pixels (inferred from ``hfov_deg`` if omitted).
        fy: Vertical focal length in pixels (defaults to ``fx``).
        cx: Principal point X in pixels (defaults to ``W / 2``).
        cy: Principal point Y in pixels (defaults to ``H / 2``).
        hfov_deg: Assumed horizontal FOV in degrees when ``fx`` is omitted.
        kp_conf_thr: Minimum torso keypoint confidence.
        patch_radius_px: Half-width of median depth sampling patch.

    Returns:
        :class:`TorsoDistance3D` with metric distance and 3D coordinates.
    """
    dmap = np.asarray(depth_map, dtype=np.float32)
    img_h, img_w = dmap.shape[:2]
    fx_val = focal_px_from_hfov(img_w, hfov_deg) if fx is None else float(fx)
    fy_val = fx_val if fy is None else float(fy)
    cx_val = 0.5 * img_w if cx is None else float(cx)
    cy_val = 0.5 * img_h if cy is None else float(cy)

    pu, pv, pz = _torso_point_and_depth(
        dmap,
        parent_kps,
        parent_box,
        kp_conf_thr=kp_conf_thr,
        patch_radius_px=patch_radius_px,
        person_mask=parent_mask,
        erode_px=erode_px,
    )
    cu, cv, cz = _torso_point_and_depth(
        dmap,
        child_kps,
        child_box,
        kp_conf_thr=kp_conf_thr,
        patch_radius_px=patch_radius_px,
        person_mask=child_mask,
        erode_px=erode_px,
    )

    p_xyz = backproject_pixel_3d(pu, pv, pz, fx=fx_val, fy=fy_val, cx=cx_val, cy=cy_val)
    c_xyz = backproject_pixel_3d(cu, cv, cz, fx=fx_val, fy=fy_val, cx=cx_val, cy=cy_val)

    if all(math.isfinite(v) for v in p_xyz) and all(math.isfinite(v) for v in c_xyz):
        dist = float(
            math.sqrt(
                (p_xyz[0] - c_xyz[0]) ** 2
                + (p_xyz[1] - c_xyz[1]) ** 2
                + (p_xyz[2] - c_xyz[2]) ** 2
            )
        )
        dz = abs(pz - cz)
    else:
        dist = float("nan")
        dz = float("nan")

    return TorsoDistance3D(
        distance_m=dist,
        parent_xyz_m=p_xyz,
        child_xyz_m=c_xyz,
        parent_z_m=pz,
        child_z_m=cz,
        delta_z_m=dz,
    )


def depth_gate_partner_gaze(
    is_partner_2d: np.ndarray | Sequence[bool] | bool,
    z_gaze_m: np.ndarray | Sequence[float] | float,
    z_partner_m: np.ndarray | Sequence[float] | float,
    *,
    delta_z_m: float = DEFAULT_DEPTH_GATE_DELTA_Z_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Gate 2D partner-looking hits using metric depth consistency ``|Z_gaze - Z_partner| <= delta_z_m``.

    Eliminates 2D bounding-box false positives where the gaze ray actually lands
    on a background wall/shelf or foreground object at a different depth than
    the partner. When either depth sample is missing/NaN or non-positive, the
    2D prediction passes through conservatively unchanged.

    Args:
        is_partner_2d: Boolean mask (or scalar) of 2D partner-looking hits.
        z_gaze_m: Metric depth (meters) at the predicted 2D gaze target.
        z_partner_m: Metric depth (meters) of the partner (head/torso).
        delta_z_m: Maximum allowed ``|Z_gaze - Z_partner|`` in meters (default 0.20 m).

    Returns:
        ``(gated_is_partner, demoted_mask)`` as boolean NumPy arrays.
    """
    hit_2d = np.asarray(is_partner_2d, dtype=bool)
    zg = np.asarray(z_gaze_m, dtype=np.float64)
    zp = np.asarray(z_partner_m, dtype=np.float64)
    hit_2d, zg, zp = np.broadcast_arrays(hit_2d, zg, zp)

    valid_z = np.isfinite(zg) & np.isfinite(zp) & (zg > 0.0) & (zp > 0.0)
    with np.errstate(invalid="ignore"):
        mismatch = valid_z & (np.abs(zg - zp) > float(delta_z_m))
    demoted = hit_2d & mismatch
    gated = hit_2d & ~demoted
    return gated.astype(bool), demoted.astype(bool)


def depth_gate_gaze_labels(
    labels_2d: Sequence[str],
    z_gaze_m: Sequence[float] | np.ndarray,
    z_partner_m: Sequence[float] | np.ndarray,
    *,
    delta_z_m: float = DEFAULT_DEPTH_GATE_DELTA_Z_M,
    partner_labels: Sequence[str] = ("partner_face", "partner_body"),
    demoted_label: str = "not_partner",
) -> tuple[list[str], np.ndarray]:
    """Demote 2D ``partner_face`` / ``partner_body`` labels to ``not_partner`` on depth mismatch."""
    partner_set = set(partner_labels)
    is_partner = np.asarray([lbl in partner_set for lbl in labels_2d], dtype=bool)
    _, demoted = depth_gate_partner_gaze(
        is_partner, z_gaze_m, z_partner_m, delta_z_m=delta_z_m
    )
    out = [
        demoted_label if bool(dem) else str(lbl) for lbl, dem in zip(labels_2d, demoted)
    ]
    return out, demoted


# ---------------------------------------------------------------------------
# Compact shared depth cache (feeds both visibility.py and gaze_metrics.py)
# ---------------------------------------------------------------------------

DEFAULT_DEPTH_CACHE_MAX_WIDTH = 240
_KP_NAME_TO_IDX: dict[str, int] = {f"kp_{k:03d}": k for k in range(17)}


def save_depth_cache(
    path: Path | str,
    depth_maps_by_frame: dict[int, np.ndarray],
    *,
    max_width: int | None = DEFAULT_DEPTH_CACHE_MAX_WIDTH,
    orig_size: tuple[int, int] | None = None,
) -> Path:
    """Save per-frame metric depth maps as a compact ``float16`` ``.npz`` cache.

    Args:
        path: Output ``.npz`` file path (e.g. ``intermediate/depth_cache.npz``).
        depth_maps_by_frame: Mapping ``{frame_idx: (H, W) depth_map_m}``.
        max_width: Optional maximum width for downsampling before ``float16``
            storage (preserves aspect ratio; ``None`` keeps native resolution).
        orig_size: Optional ``(orig_w, orig_h)`` source frame size to record
            when ``depth_maps_by_frame`` was already downsampled prior to saving.

    Returns:
        Written cache path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not depth_maps_by_frame:
        np.savez(
            out_path,
            frame_idx=np.zeros(0, dtype=np.int32),
            depth_maps=np.zeros((0, 0, 0), dtype=np.float16),
            orig_size=np.asarray(
                (
                    [int(orig_size[0]), int(orig_size[1])]
                    if orig_size is not None
                    else [0, 0]
                ),
                dtype=np.int32,
            ),
        )
        return out_path

    ordered = sorted(int(f) for f in depth_maps_by_frame.keys())
    first = np.asarray(depth_maps_by_frame[ordered[0]], dtype=np.float32)
    map_h, map_w = int(first.shape[0]), int(first.shape[1])
    if orig_size is not None and int(orig_size[0]) > 0 and int(orig_size[1]) > 0:
        orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
    else:
        orig_w, orig_h = map_w, map_h

    target_w, target_h = map_w, map_h
    if max_width is not None and map_w > int(max_width) > 0:
        target_w = int(max_width)
        target_h = max(1, int(round(map_h * (target_w / float(map_w)))))

    if (target_w, target_h) != (map_w, map_h):
        import cv2

        stacked = np.stack(
            [
                cv2.resize(
                    np.asarray(depth_maps_by_frame[f], dtype=np.float32),
                    (target_w, target_h),
                    interpolation=cv2.INTER_AREA,
                )
                for f in ordered
            ],
            axis=0,
        )
    else:
        stacked = np.stack(
            [np.asarray(depth_maps_by_frame[f], dtype=np.float32) for f in ordered],
            axis=0,
        )

    stacked = np.where(np.isfinite(stacked), np.clip(stacked, 0.0, 65000.0), np.nan)
    np.savez(
        out_path,
        frame_idx=np.asarray(ordered, dtype=np.int32),
        depth_maps=stacked.astype(np.float16),
        orig_size=np.asarray([orig_w, orig_h], dtype=np.int32),
    )
    return out_path


def load_depth_cache(
    path: Path | str,
    *,
    resize_to_orig: bool = True,
    target_size: tuple[int, int] | None = None,
) -> dict[int, np.ndarray]:
    """Load per-frame metric depth maps written by :func:`save_depth_cache`.

    Args:
        path: Path to ``depth_cache.npz``.
        resize_to_orig: When True (default) and ``target_size`` is omitted,
            bilinearly upsample cached maps back to the stored ``orig_size``.
            Set False to keep compact maps in RAM (coordinate scaling handled
            by callers).
        target_size: Optional ``(width, height)`` override to resize maps to.

    Returns:
        Dict mapping ``frame_idx -> (H, W) float32`` depth map in meters.
    """
    with np.load(Path(path), allow_pickle=False) as data:
        frame_idx = data["frame_idx"].astype(np.int64)
        maps = data["depth_maps"].astype(np.float32)
        orig_size = (
            tuple(int(v) for v in data["orig_size"].ravel()[:2])
            if "orig_size" in data.files
            else (0, 0)
        )

    if len(frame_idx) == 0:
        return {}

    desired: tuple[int, int] | None = None
    if target_size is not None and target_size[0] > 0 and target_size[1] > 0:
        desired = (int(target_size[0]), int(target_size[1]))
    elif resize_to_orig and orig_size[0] > 0 and orig_size[1] > 0:
        desired = orig_size

    out: dict[int, np.ndarray] = {}
    if desired is not None and (maps.shape[2], maps.shape[1]) != desired:
        import cv2

        for f, dmap in zip(frame_idx, maps):
            out[int(f)] = cv2.resize(
                dmap, desired, interpolation=cv2.INTER_LINEAR
            ).astype(np.float32)
    else:
        for f, dmap in zip(frame_idx, maps):
            out[int(f)] = np.asarray(dmap, dtype=np.float32)
    return out


def extract_keypoint_depth_cues(
    depth_maps: dict[int, np.ndarray] | Path | str,
    pose_df: Any,
    *,
    image_size: tuple[int, int] | None = None,
    patch_radius_px: int = 4,
) -> dict[str, np.ndarray]:
    """Sample per-keypoint median metric depth ``kp_depth_m`` for ``visibility.py``.

    Accepts either an in-memory ``{frame_idx: (H, W) depth_map}`` dict or a path
    to ``depth_cache.npz``. Automatically scales pixel coordinates when the
    cached depth map is downsampled relative to ``image_size`` (or the cache's
    stored ``orig_size``).

    Returns:
        Dict with ``frame_idx`` ``(M,) int32``, ``track_id`` ``(M,) int32``,
        and ``kp_depth_m`` ``(M, 17) float32`` (``nan`` where unavailable).
    """
    resolved_size = image_size
    if isinstance(depth_maps, (str, Path)):
        p = Path(depth_maps)
        if not p.is_file():
            return {
                "frame_idx": np.zeros(0, dtype=np.int32),
                "track_id": np.zeros(0, dtype=np.int32),
                "kp_depth_m": np.zeros((0, 17), dtype=np.float32),
            }
        with np.load(p, allow_pickle=False) as data:
            f_arr = data["frame_idx"].astype(np.int64)
            m_arr = data["depth_maps"].astype(np.float32)
            if resolved_size is None and "orig_size" in data.files:
                sz = data["orig_size"].ravel()
                if sz.size >= 2 and int(sz[0]) > 0 and int(sz[1]) > 0:
                    resolved_size = (int(sz[0]), int(sz[1]))
        maps_dict = {int(f): m_arr[i] for i, f in enumerate(f_arr)}
    else:
        maps_dict = {
            int(f): np.asarray(m, dtype=np.float32) for f, m in depth_maps.items()
        }

    if pose_df is None or len(pose_df) == 0 or not maps_dict:
        return {
            "frame_idx": np.zeros(0, dtype=np.int32),
            "track_id": np.zeros(0, dtype=np.int32),
            "kp_depth_m": np.zeros((0, 17), dtype=np.float32),
        }

    kp_idx = pose_df["keypoint_name"].map(_KP_NAME_TO_IDX)
    work = pose_df.assign(_k=kp_idx)
    f_list: list[int] = []
    t_list: list[int] = []
    z_list: list[np.ndarray] = []

    for (fidx, tid), grp in work.groupby(["frame_idx", "track_id"], sort=True):
        f_int = int(fidx)
        dmap = maps_dict.get(f_int)
        if dmap is None or dmap.ndim != 2 or dmap.size == 0:
            continue
        dm_h, dm_w = dmap.shape
        if resolved_size is not None and resolved_size[0] > 0 and resolved_size[1] > 0:
            sx = dm_w / float(resolved_size[0])
            sy = dm_h / float(resolved_size[1])
        else:
            sx = 1.0
            sy = 1.0
        eff_rad = (
            max(1, int(round(patch_radius_px * min(sx, sy))))
            if patch_radius_px > 0
            else 0
        )

        z_vec = np.full(17, np.nan, dtype=np.float32)
        ks = grp["_k"].to_numpy()
        xs = grp["x_m"].to_numpy(dtype=np.float64)
        ys = grp["y_m"].to_numpy(dtype=np.float64)
        for k_val, x_val, y_val in zip(ks, xs, ys):
            if k_val is None or (isinstance(k_val, float) and math.isnan(k_val)):
                continue
            if not (math.isfinite(x_val) and math.isfinite(y_val)):
                continue
            k_int = int(k_val)
            if 0 <= k_int < 17:
                z_vec[k_int] = sample_depth_patch(
                    dmap, x_val * sx, y_val * sy, radius_px=eff_rad
                )
        f_list.append(f_int)
        t_list.append(int(tid))
        z_list.append(z_vec)

    if not f_list:
        return {
            "frame_idx": np.zeros(0, dtype=np.int32),
            "track_id": np.zeros(0, dtype=np.int32),
            "kp_depth_m": np.zeros((0, 17), dtype=np.float32),
        }
    return {
        "frame_idx": np.asarray(f_list, dtype=np.int32),
        "track_id": np.asarray(t_list, dtype=np.int32),
        "kp_depth_m": np.stack(z_list, axis=0),
    }


# ---------------------------------------------------------------------------
# 1:1 Transformers loader & batched FP16 inference for DA3METRIC-LARGE
# ---------------------------------------------------------------------------


def build_da3_state_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Map all 402 DA3METRIC-LARGE depth weights 1:1 to ``DepthAnythingForDepthEstimation``."""
    hf_sd: dict[str, Any] = {}

    # 1. DINOv2-Large backbone embeddings & layernorm
    hf_sd["backbone.embeddings.cls_token"] = raw["model.backbone.pretrained.cls_token"]
    hf_sd["backbone.embeddings.position_embeddings"] = raw[
        "model.backbone.pretrained.pos_embed"
    ]
    hf_sd["backbone.embeddings.patch_embeddings.projection.weight"] = raw[
        "model.backbone.pretrained.patch_embed.proj.weight"
    ]
    hf_sd["backbone.embeddings.patch_embeddings.projection.bias"] = raw[
        "model.backbone.pretrained.patch_embed.proj.bias"
    ]
    hf_sd["backbone.layernorm.weight"] = raw["model.backbone.pretrained.norm.weight"]
    hf_sd["backbone.layernorm.bias"] = raw["model.backbone.pretrained.norm.bias"]

    # 2. DINOv2-Large 24 transformer blocks
    for i in range(24):
        sp = f"model.backbone.pretrained.blocks.{i}"
        dp = f"backbone.encoder.layer.{i}"
        hf_sd[f"{dp}.norm1.weight"] = raw[f"{sp}.norm1.weight"]
        hf_sd[f"{dp}.norm1.bias"] = raw[f"{sp}.norm1.bias"]
        hf_sd[f"{dp}.norm2.weight"] = raw[f"{sp}.norm2.weight"]
        hf_sd[f"{dp}.norm2.bias"] = raw[f"{sp}.norm2.bias"]
        wq, wk, wv = raw[f"{sp}.attn.qkv.weight"].chunk(3, dim=0)
        bq, bk, bv = raw[f"{sp}.attn.qkv.bias"].chunk(3, dim=0)
        hf_sd[f"{dp}.attention.attention.query.weight"] = wq
        hf_sd[f"{dp}.attention.attention.query.bias"] = bq
        hf_sd[f"{dp}.attention.attention.key.weight"] = wk
        hf_sd[f"{dp}.attention.attention.key.bias"] = bk
        hf_sd[f"{dp}.attention.attention.value.weight"] = wv
        hf_sd[f"{dp}.attention.attention.value.bias"] = bv
        hf_sd[f"{dp}.attention.output.dense.weight"] = raw[f"{sp}.attn.proj.weight"]
        hf_sd[f"{dp}.attention.output.dense.bias"] = raw[f"{sp}.attn.proj.bias"]
        hf_sd[f"{dp}.layer_scale1.lambda1"] = raw[f"{sp}.ls1.gamma"]
        hf_sd[f"{dp}.layer_scale2.lambda1"] = raw[f"{sp}.ls2.gamma"]
        hf_sd[f"{dp}.mlp.fc1.weight"] = raw[f"{sp}.mlp.fc1.weight"]
        hf_sd[f"{dp}.mlp.fc1.bias"] = raw[f"{sp}.mlp.fc1.bias"]
        hf_sd[f"{dp}.mlp.fc2.weight"] = raw[f"{sp}.mlp.fc2.weight"]
        hf_sd[f"{dp}.mlp.fc2.bias"] = raw[f"{sp}.mlp.fc2.bias"]

    # 3. DPT reassemble stage
    for i in range(4):
        hf_sd[f"neck.reassemble_stage.layers.{i}.projection.weight"] = raw[
            f"model.head.projects.{i}.weight"
        ]
        hf_sd[f"neck.reassemble_stage.layers.{i}.projection.bias"] = raw[
            f"model.head.projects.{i}.bias"
        ]
        if i in (0, 1, 3):
            hf_sd[f"neck.reassemble_stage.layers.{i}.resize.weight"] = raw[
                f"model.head.resize_layers.{i}.weight"
            ]
            hf_sd[f"neck.reassemble_stage.layers.{i}.resize.bias"] = raw[
                f"model.head.resize_layers.{i}.bias"
            ]

    # 4. DPT scratch lateral convs
    for i in range(4):
        hf_sd[f"neck.convs.{i}.weight"] = raw[
            f"model.head.scratch.layer{i + 1}_rn.weight"
        ]

    # 5. DPT feature fusion stage (reversed order: refinenet4 -> layers.0, ..., refinenet1 -> layers.3)
    for hf_idx, da_idx in ((0, 4), (1, 3), (2, 2), (3, 1)):
        sp = f"model.head.scratch.refinenet{da_idx}"
        dp = f"neck.fusion_stage.layers.{hf_idx}"
        hf_sd[f"{dp}.projection.weight"] = raw[f"{sp}.out_conv.weight"]
        hf_sd[f"{dp}.projection.bias"] = raw[f"{sp}.out_conv.bias"]
        for rcu_idx in (1, 2):
            src_rcu = f"{sp}.resConfUnit{rcu_idx}"
            dst_rcu = f"{dp}.residual_layer{rcu_idx}"
            if f"{src_rcu}.conv1.weight" in raw:
                hf_sd[f"{dst_rcu}.convolution1.weight"] = raw[f"{src_rcu}.conv1.weight"]
                hf_sd[f"{dst_rcu}.convolution1.bias"] = raw[f"{src_rcu}.conv1.bias"]
                hf_sd[f"{dst_rcu}.convolution2.weight"] = raw[f"{src_rcu}.conv2.weight"]
                hf_sd[f"{dst_rcu}.convolution2.bias"] = raw[f"{src_rcu}.conv2.bias"]

    # 6. Depth head
    hf_sd["head.conv1.weight"] = raw["model.head.scratch.output_conv1.weight"]
    hf_sd["head.conv1.bias"] = raw["model.head.scratch.output_conv1.bias"]
    hf_sd["head.conv2.weight"] = raw["model.head.scratch.output_conv2.0.weight"]
    hf_sd["head.conv2.bias"] = raw["model.head.scratch.output_conv2.0.bias"]
    hf_sd["head.conv3.weight"] = raw["model.head.scratch.output_conv2.2.weight"]
    hf_sd["head.conv3.bias"] = raw["model.head.scratch.output_conv2.2.bias"]

    return hf_sd


def _resolve_da3_checkpoint(weights_path: str | Path) -> Path:
    path = Path(weights_path)
    if path.is_file():
        return path
    if path.is_dir():
        direct = path / "model.safetensors"
        if direct.exists():
            return direct
        snaps = path / "snapshots"
        if snaps.is_dir():
            matches = sorted(snaps.glob("*/model.safetensors"))
            if matches:
                return matches[-1]
        matches = sorted(path.rglob("*.safetensors"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"DA3METRIC-LARGE safetensors not found at: {weights_path}")


def load_da3_metric_large(
    weights_path: str | Path,
    *,
    device: str = "cuda",
    half: bool = True,
) -> Any:
    """Load ``DA3METRIC-LARGE`` 1:1 into ``transformers.DepthAnythingForDepthEstimation``.

    Replaces the head's final ReLU/Sigmoid with ``nn.Identity()`` so forward
    output ``predicted_depth`` returns unclipped raw log-depth for
    ``Z = (f / 300) * exp(raw)``.

    Args:
        weights_path: Path to ``model.safetensors`` or directory containing it.
        device: Torch device (``"cuda"``, ``"cuda:0"``, ``"cpu"``, ...).
        half: Cast model to FP16 when running on GPU.

    Returns:
        Evaluated ``DepthAnythingForDepthEstimation`` model on ``device``.
    """
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file
    from transformers import (
        DepthAnythingConfig,
        DepthAnythingForDepthEstimation,
        Dinov2Config,
    )

    ckpt = _resolve_da3_checkpoint(weights_path)
    raw = load_file(str(ckpt))

    backbone_cfg = Dinov2Config(
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        mlp_ratio=4,
        image_size=518,
        patch_size=14,
        out_features=["stage5", "stage12", "stage18", "stage24"],
        reshape_hidden_states=False,
    )
    cfg = DepthAnythingConfig(
        backbone_config=backbone_cfg,
        reassemble_hidden_size=1024,
        reassemble_factors=[4, 2, 1, 0.5],
        neck_hidden_sizes=[256, 512, 1024, 1024],
        fusion_hidden_size=256,
        head_in_index=-1,
        head_hidden_size=32,
        depth_estimation_type="relative",
        max_depth=1,
    )
    model = DepthAnythingForDepthEstimation(cfg)
    hf_sd = build_da3_state_dict(raw)
    missing, unexpected = model.load_state_dict(hf_sd, strict=False)
    bad_missing = [k for k in missing if k not in _HF_ALLOWED_MISSING]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"DA3METRIC-LARGE key mismatch: {len(bad_missing)} missing "
            f"({bad_missing[:5]}), {len(unexpected)} unexpected ({unexpected[:5]})."
        )

    # Preserve unclipped raw log-depth for Z = (f / 300) * exp(raw).
    model.head.activation2 = nn.Identity()
    model.head.max_depth = 1.0

    on_cpu = str(device).startswith("cpu")
    dtype = torch.float16 if (half and not on_cpu) else torch.float32
    model.to(device=device, dtype=dtype).eval()
    return model


def preprocess_da3_batch(
    images: Sequence[np.ndarray],
    *,
    input_size: tuple[int, int] = DEFAULT_DA3_INPUT_SIZE,
    input_format: str = "bgr",
    device: str = "cpu",
    dtype: Any | None = None,
) -> Any:
    """Resize images to ``(width, height)`` (divisible by 14) and ImageNet-normalize."""
    import cv2
    import torch

    in_w, in_h = int(input_size[0]), int(input_size[1])
    arrs = []
    for im in images:
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if input_format == "bgr" else im
        resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_CUBIC)
        arrs.append(resized)
    batch = np.stack(arrs, axis=0)
    use_dtype = torch.float32 if dtype is None else dtype
    x = (
        torch.from_numpy(batch)
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
        / 255.0
    )
    mean = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(
        1, 3, 1, 1
    )
    std = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(
        1, 3, 1, 1
    )
    return ((x - mean) / std).to(use_dtype)


def predict_metric_depth_batch(
    model: Any,
    images: Sequence[np.ndarray],
    *,
    input_size: tuple[int, int] = DEFAULT_DA3_INPUT_SIZE,
    focal_px: float | None = None,
    hfov_deg: float = DEFAULT_HFOV_DEG,
    scale_factor: float = 1.0,
    batch_size: int = 16,
    input_format: str = "bgr",
    device: str | None = None,
    half: bool = True,
    resize_to_orig: bool = True,
) -> list[np.ndarray]:
    """Run batched FP16 DA3METRIC-LARGE inference and return metric depth maps (meters).

    Args:
        model: Model from :func:`load_da3_metric_large` (or mock callable returning
            an object with ``.predicted_depth``).
        images: Sequence of ``(H, W, 3)`` uint8 images (BGR by default).
        input_size: ``(width, height)`` multiple of 14 (default ``(504, 280)``).
        focal_px: Focal length at ``input_size[0]`` pixels; inferred from
            ``hfov_deg`` when omitted.
        hfov_deg: Assumed horizontal FOV in degrees (default 86 deg).
        scale_factor: Optional global metric calibration multiplier.
        batch_size: Frames per forward pass.
        input_format: ``"bgr"`` or ``"rgb"``.
        device: Torch device override (inferred from ``model`` when omitted).
        half: Use FP16 inputs on GPU.
        resize_to_orig: Bilinearly resize each depth map to the source frame's
            ``(H, W)``.

    Returns:
        List of 2D float32 metric depth maps in meters.
    """
    import cv2
    import torch

    if not images:
        return []

    if device is None:
        try:
            device = str(next(model.parameters()).device)
        except (AttributeError, StopIteration):
            device = "cpu"
    on_cpu = str(device).startswith("cpu")
    use_dtype = torch.float16 if (half and not on_cpu) else torch.float32
    try:
        use_dtype = next(model.parameters()).dtype
    except (AttributeError, StopIteration):
        pass

    f_in = (
        focal_px_from_hfov(input_size[0], hfov_deg)
        if focal_px is None
        else float(focal_px)
    )
    depth_maps: list[np.ndarray] = []
    step = max(1, int(batch_size))

    for start in range(0, len(images), step):
        chunk = images[start : start + step]
        pixel_values = preprocess_da3_batch(
            chunk,
            input_size=input_size,
            input_format=input_format,
            device=device,
            dtype=use_dtype,
        )
        with torch.inference_mode():
            pred = model(pixel_values=pixel_values).predicted_depth
        raw_np = pred.float().cpu().numpy()
        for idx, raw_frame in enumerate(raw_np):
            z_map = raw_to_metric_depth(raw_frame, f_in, scale_factor=scale_factor)
            if resize_to_orig:
                orig_h, orig_w = int(chunk[idx].shape[0]), int(chunk[idx].shape[1])
                if z_map.shape != (orig_h, orig_w):
                    z_map = cv2.resize(
                        z_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
                    ).astype(np.float32)
            depth_maps.append(z_map)
    return depth_maps


# ---------------------------------------------------------------------------
# CLI: python -m gaze_analysis.depth_metric (shared DA3 depth cache pre-pass)
# ---------------------------------------------------------------------------


def _list_indexed_frames_with_ts(
    frames_dir: Path,
) -> list[tuple[int, Path, float | None]]:
    """Return sorted ``(frame_idx, image_path, timestamp_s)`` tuples from ``frames_dir``."""
    frames_dir = Path(frames_dir)
    if not frames_dir.is_dir():
        return []
    index_csv = frames_dir / "frame_index.csv"
    items: list[tuple[int, Path, float | None]] = []
    if index_csv.is_file():
        import pandas as pd

        idx_df = pd.read_csv(index_csv)
        if {"frame_idx", "image_name"} <= set(idx_df.columns):
            has_ts = "timestamp_s" in idx_df.columns
            ts_iter = (
                idx_df["timestamp_s"].to_numpy(dtype=float)
                if has_ts
                else [None] * len(idx_df)
            )
            for fidx, img_name, ts_val in zip(
                idx_df["frame_idx"].astype(int),
                idx_df["image_name"].astype(str),
                ts_iter,
            ):
                img_path = frames_dir / img_name
                if img_path.is_file():
                    t_opt = (
                        float(ts_val)
                        if ts_val is not None and math.isfinite(float(ts_val))
                        else None
                    )
                    items.append((int(fidx), img_path, t_opt))
            items.sort(key=lambda item: item[0])
            return items
    for pos, img_path in enumerate(sorted(frames_dir.glob("*.jpg"))):
        items.append((pos, img_path, None))
    return items


def _list_indexed_frames(frames_dir: Path) -> list[tuple[int, Path]]:
    """Return sorted ``(frame_idx, image_path)`` pairs from ``frames_dir``."""
    return [(fidx, path) for fidx, path, _ in _list_indexed_frames_with_ts(frames_dir)]


def _select_strided_keyframes(
    items: Sequence[tuple[int, Path, float | None]],
    stride: int,
) -> tuple[list[int], list[list[int]]]:
    """Split frames into contiguous segments and select strided keyframes per segment.

    Always includes both endpoints of each contiguous segment so intermediate
    frames are strictly linearly interpolated (never extrapolated or blended
    across block boundaries).
    """
    n = len(items)
    if n == 0:
        return [], []
    step = max(1, int(stride))

    ts_list = [it[2] for it in items]
    all_ts = all(t is not None and math.isfinite(t) for t in ts_list)
    gap_thr: float | None = None
    if all_ts and n >= 2:
        ts_arr = np.asarray(ts_list, dtype=float)
        diffs = np.diff(ts_arr)
        pos = diffs[diffs > 0.0]
        if pos.size > 0:
            small = pos[pos <= 1.0]
            med_dt = (
                float(np.median(small)) if small.size > 0 else float(np.median(pos))
            )
            gap_thr = max(1.0, 3.0 * med_dt)

    segments: list[list[int]] = [[0]]
    for pos_i in range(1, n):
        is_break = False
        if gap_thr is not None:
            t_prev = items[pos_i - 1][2]
            t_curr = items[pos_i][2]
            assert t_prev is not None and t_curr is not None
            is_break = (t_curr - t_prev) > gap_thr
        else:
            is_break = (items[pos_i][0] - items[pos_i - 1][0]) > max(step * 2, 5)
        if is_break:
            segments.append([pos_i])
        else:
            segments[-1].append(pos_i)

    kf_positions: list[int] = []
    for seg in segments:
        if step <= 1 or len(seg) <= 2:
            kf_positions.extend(seg)
        else:
            seg_kfs = list(seg[::step])
            if seg_kfs[-1] != seg[-1]:
                seg_kfs.append(seg[-1])
            kf_positions.extend(seg_kfs)
    return kf_positions, segments


def interpolate_strided_depth_maps(
    items: Sequence[tuple[int, Path, float | None]],
    segments: Sequence[Sequence[int]],
    kf_maps: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Linearly interpolate intermediate depth maps between strided keyframes."""
    out: dict[int, np.ndarray] = dict(kf_maps)
    for seg in segments:
        avail = [pos for pos in seg if items[pos][0] in kf_maps]
        if len(avail) < 2:
            continue
        seg_pos_to_rank = {pos: r for r, pos in enumerate(seg)}
        for left_pos, right_pos in zip(avail[:-1], avail[1:]):
            r_left = seg_pos_to_rank[left_pos]
            r_right = seg_pos_to_rank[right_pos]
            if r_right - r_left <= 1:
                continue
            z_left = kf_maps[items[left_pos][0]]
            z_right = kf_maps[items[right_pos][0]]
            t_left = items[left_pos][2]
            t_right = items[right_pos][2]
            use_ts = (
                t_left is not None
                and t_right is not None
                and math.isfinite(t_left)
                and math.isfinite(t_right)
                and t_right > t_left
            )
            for mid_rank in range(r_left + 1, r_right):
                mid_pos = seg[mid_rank]
                f_mid = items[mid_pos][0]
                if f_mid in out:
                    continue
                t_mid = items[mid_pos][2]
                if use_ts and t_mid is not None and math.isfinite(t_mid):
                    assert t_left is not None and t_right is not None
                    alpha = float(
                        np.clip((t_mid - t_left) / (t_right - t_left), 0.0, 1.0)
                    )
                else:
                    alpha = float(mid_rank - r_left) / float(r_right - r_left)
                out[f_mid] = (
                    np.float32(1.0 - alpha) * z_left + np.float32(alpha) * z_right
                ).astype(np.float32)
    return out


def _decode_rgb_u8_chw_for_da3(img_path: Path) -> Any | None:
    """Decode one JPEG to ``(3, H, W)`` uint8 RGB tensor via torchvision (cv2 fallback)."""
    import torch

    try:
        from torchvision.io import ImageReadMode, decode_jpeg

        raw = np.fromfile(img_path, dtype=np.uint8)
        return decode_jpeg(torch.from_numpy(raw), mode=ImageReadMode.RGB)
    except Exception:
        import cv2

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous()


def build_depth_cache_for_frames(
    frames_dir: Path | str,
    output_path: Path | str,
    *,
    depth_model: str | Path = DEFAULT_DA3_MODEL,
    device: str = "auto",
    batch_size: int = 16,
    max_width: int = DEFAULT_DEPTH_CACHE_MAX_WIDTH,
    stride: int = DEFAULT_DA3_STRIDE,
    predictor: Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]] | None = None,
) -> Path:
    """Run DA3METRIC-LARGE over extracted frames and save ``depth_cache.npz``.

    Uses 8-thread async JPEG prefetch, temporal striding (``stride=2`` default
    for 2.5 fps with linear temporal interpolation across intermediate frames),
    pinned uint8 H2D + GPU resize/exp/area-pool on CUDA, and uncompressed
    ``np.savez`` for fast I/O.

    Args:
        frames_dir: Directory holding extracted JPEGs and optional ``frame_index.csv``.
        output_path: Destination ``.npz`` path (e.g. ``intermediate/depth_cache.npz``).
        depth_model: Local path or Hugging Face ID for ``DA3METRIC-LARGE``.
        device: Torch device (``"auto"``, ``"cuda"``, ``"cuda:0"``, ``"cpu"``).
        batch_size: Frames per forward batch.
        max_width: Maximum width of cached ``float16`` depth maps (default 240).
        stride: Run DA3 every N-th frame per contiguous segment and linearly
            interpolate intermediate frames (default ``2``; ``1`` for every frame).
        predictor: Optional injectable callable ``images -> depth_maps`` for
            CPU unit testing without loading torch/DA3.

    Returns:
        Written ``depth_cache.npz`` path.
    """
    import cv2

    items = _list_indexed_frames_with_ts(Path(frames_dir))
    if not items:
        return save_depth_cache(output_path, {}, max_width=None)

    stride_val = max(1, int(stride))
    kf_positions, segments = _select_strided_keyframes(items, stride_val)
    kf_pairs = [(items[pos][0], items[pos][1]) for pos in kf_positions]
    step = max(1, int(batch_size))
    batches = [kf_pairs[s : s + step] for s in range(0, len(kf_pairs), step)]

    compact_maps: dict[int, np.ndarray] = {}
    orig_size: tuple[int, int] | None = None
    target_size: tuple[int, int] | None = None

    def _compute_sizes(
        orig_w: int, orig_h: int
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        if max_width and orig_w > int(max_width) > 0:
            tw = int(max_width)
            th = max(1, int(round(orig_h * (tw / float(orig_w)))))
            return (orig_w, orig_h), (tw, th)
        return (orig_w, orig_h), (orig_w, orig_h)

    if predictor is None:
        import torch
        import torch.nn.functional as nn_f

        from video_inference.device import resolve_device

        resolved = resolve_device(device)
        if resolved == "cuda":
            resolved = "cuda:0"
        on_cuda = str(resolved).startswith("cuda")
        model = load_da3_metric_large(depth_model, device=resolved)

        if on_cuda:
            try:
                model_dtype = next(model.parameters()).dtype
            except (AttributeError, StopIteration):
                model_dtype = torch.float16
            in_w, in_h = DEFAULT_DA3_INPUT_SIZE
            coeff = float(focal_px_from_hfov(in_w, DEFAULT_HFOV_DEG) / 300.0)
            mean_gpu = torch.tensor(
                _IMAGENET_MEAN, device=resolved, dtype=torch.float32
            ).view(1, 3, 1, 1)
            std_gpu = torch.tensor(
                _IMAGENET_STD, device=resolved, dtype=torch.float32
            ).view(1, 3, 1, 1)

            with ThreadPoolExecutor(max_workers=8) as pool:

                def _decode_gpu_batch(
                    chunk: list[tuple[int, Path]],
                ) -> tuple[list[int], list[Any]]:
                    decoded = list(
                        pool.map(
                            lambda item: (item[0], _decode_rgb_u8_chw_for_da3(item[1])),
                            chunk,
                        )
                    )
                    fidxs = [f for f, t in decoded if t is not None]
                    tensors = [t for _, t in decoded if t is not None]
                    return fidxs, tensors

                pending = (
                    pool.submit(_decode_gpu_batch, batches[0]) if batches else None
                )
                for b_idx in range(len(batches)):
                    assert pending is not None
                    chunk_fidxs, chunk_tensors = pending.result()
                    if b_idx + 1 < len(batches):
                        pending = pool.submit(_decode_gpu_batch, batches[b_idx + 1])
                    if not chunk_tensors:
                        continue
                    if orig_size is None:
                        orig_h = int(chunk_tensors[0].shape[1])
                        orig_w = int(chunk_tensors[0].shape[2])
                        orig_size, target_size = _compute_sizes(orig_w, orig_h)
                    assert target_size is not None
                    tw, th = target_size

                    with torch.inference_mode():
                        same_shape = len({tuple(t.shape) for t in chunk_tensors}) == 1
                        if same_shape:
                            batch_u8 = torch.stack(chunk_tensors, dim=0).pin_memory()
                            x_f = batch_u8.to(
                                device=resolved, non_blocking=True
                            ).float()
                            x_res = nn_f.interpolate(
                                x_f,
                                size=(in_h, in_w),
                                mode="bicubic",
                                align_corners=False,
                                antialias=True,
                            )
                        else:
                            resized_list = []
                            for t_u8 in chunk_tensors:
                                x1 = (
                                    t_u8.unsqueeze(0)
                                    .pin_memory()
                                    .to(device=resolved, non_blocking=True)
                                    .float()
                                )
                                resized_list.append(
                                    nn_f.interpolate(
                                        x1,
                                        size=(in_h, in_w),
                                        mode="bicubic",
                                        align_corners=False,
                                        antialias=True,
                                    )
                                )
                            x_res = torch.cat(resized_list, dim=0)
                        pixel_values = (
                            (x_res * (1.0 / 255.0) - mean_gpu) / std_gpu
                        ).to(model_dtype)
                        pred = model(pixel_values=pixel_values).predicted_depth
                        raw_gpu = pred.float().clamp(-10.0, 10.0)
                        z_gpu = coeff * torch.exp(raw_gpu)
                        if z_gpu.ndim == 2:
                            z_gpu = z_gpu.unsqueeze(0)
                        if (int(z_gpu.shape[2]), int(z_gpu.shape[1])) != (tw, th):
                            if int(z_gpu.shape[2]) >= tw and int(z_gpu.shape[1]) >= th:
                                z_gpu = nn_f.interpolate(
                                    z_gpu.unsqueeze(1), size=(th, tw), mode="area"
                                ).squeeze(1)
                            else:
                                z_gpu = nn_f.interpolate(
                                    z_gpu.unsqueeze(1),
                                    size=(th, tw),
                                    mode="bilinear",
                                    align_corners=False,
                                ).squeeze(1)
                        z_np = z_gpu.cpu().numpy()

                    for fidx, arr in zip(chunk_fidxs, z_np):
                        compact_maps[int(fidx)] = arr
        else:

            def _predict_cpu(imgs: Sequence[np.ndarray]) -> list[np.ndarray]:
                return predict_metric_depth_batch(
                    model,
                    imgs,
                    batch_size=len(imgs),
                    device=resolved,
                    resize_to_orig=False,
                )

            predictor = _predict_cpu

    if predictor is not None:
        with ThreadPoolExecutor(max_workers=8) as pool:

            def _decode_bgr_batch(
                chunk: list[tuple[int, Path]],
            ) -> tuple[list[int], list[np.ndarray]]:
                decoded = list(
                    pool.map(
                        lambda item: (item[0], cv2.imread(str(item[1]))),
                        chunk,
                    )
                )
                fidxs = [f for f, im in decoded if im is not None]
                imgs = [im for _, im in decoded if im is not None]
                return fidxs, imgs

            pending_cpu = (
                pool.submit(_decode_bgr_batch, batches[0]) if batches else None
            )
            for b_idx in range(len(batches)):
                assert pending_cpu is not None
                chunk_fidxs, chunk_imgs = pending_cpu.result()
                if b_idx + 1 < len(batches):
                    pending_cpu = pool.submit(_decode_bgr_batch, batches[b_idx + 1])
                if not chunk_imgs:
                    continue
                if orig_size is None:
                    orig_h, orig_w = (
                        int(chunk_imgs[0].shape[0]),
                        int(chunk_imgs[0].shape[1]),
                    )
                    orig_size, target_size = _compute_sizes(orig_w, orig_h)
                assert target_size is not None
                preds = predictor(chunk_imgs)
                tw, th = target_size
                for fidx, z_map in zip(chunk_fidxs, preds):
                    arr = np.asarray(z_map, dtype=np.float32)
                    if (arr.shape[1], arr.shape[0]) != (tw, th):
                        interp = (
                            cv2.INTER_AREA if arr.shape[1] >= tw else cv2.INTER_LINEAR
                        )
                        arr = cv2.resize(arr, (tw, th), interpolation=interp).astype(
                            np.float32
                        )
                    compact_maps[int(fidx)] = arr

    if stride_val > 1 and compact_maps:
        compact_maps = interpolate_strided_depth_maps(items, segments, compact_maps)

    return save_depth_cache(
        output_path,
        compact_maps,
        max_width=None,
        orig_size=orig_size,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``python -m gaze_analysis.depth_metric``."""
    parser = argparse.ArgumentParser(
        prog="gaze-depth-cache",
        description="Compute and save a shared DA3METRIC-LARGE depth_cache.npz once per camera.",
    )
    parser.add_argument(
        "--camera-dir",
        type=Path,
        default=None,
        help="Camera directory (defaults --frames-dir to <camera-dir>/frames and --output to intermediate/depth_cache.npz).",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Directory with extracted frames and frame_index.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .npz path (default: <camera-dir>/intermediate/depth_cache.npz).",
    )
    parser.add_argument(
        "--depth-model",
        type=str,
        default=DEFAULT_DA3_MODEL,
        help="Local path or Hugging Face ID for DA3METRIC-LARGE weights.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device (auto, cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Frames per DA3 forward batch (default: 16).",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=DEFAULT_DEPTH_CACHE_MAX_WIDTH,
        help="Maximum width for compact float16 cached maps (default: 240).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_DA3_STRIDE,
        help="Run DA3 every N-th frame and linearly interpolate intermediate frames (default: 2; use 1 for full rate).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for building the shared camera ``depth_cache.npz``."""
    args = build_arg_parser().parse_args(argv)
    camera_dir = Path(args.camera_dir) if args.camera_dir is not None else None
    if args.frames_dir is not None:
        frames_dir = Path(args.frames_dir)
    elif camera_dir is not None:
        frames_dir = camera_dir / "frames"
    else:
        raise SystemExit("Either --frames-dir or --camera-dir is required.")

    if args.output is not None:
        out_path = Path(args.output)
        if not out_path.is_absolute() and camera_dir is not None:
            out_path = camera_dir / out_path
    elif camera_dir is not None:
        out_path = camera_dir / "intermediate" / "depth_cache.npz"
    else:
        raise SystemExit("Either --output or --camera-dir is required.")

    written = build_depth_cache_for_frames(
        frames_dir,
        out_path,
        depth_model=args.depth_model,
        device=args.device,
        batch_size=args.batch_size,
        max_width=args.max_width,
        stride=args.stride,
    )
    print(f"[depth-metric] wrote {written}")


if __name__ == "__main__":
    main()

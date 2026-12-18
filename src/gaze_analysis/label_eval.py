"""Score gaze predictions against colleague portal gaze labels and calibrate thresholds."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gaze_analysis.gaze_categories import FACE_SCALE, INOUT_THRESHOLD

PERSON_TRACK = {"parent": 0, "child": 1}
FACE_FRACTION = 0.30
LABEL_TO_EVAL = {
    "partner_face": "partner_face",
    "partner_body": "partner_body",
    "object": "not_partner",
    "elsewhere": "not_partner",
}


def _in_box(x: float, y: float, box: Sequence[float], scale: float = 1.0) -> bool:
    if not all(np.isfinite(box)):
        return False
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    return (
        abs(x - cx) <= 0.5 * (box[2] - box[0]) * scale
        and abs(y - cy) <= 0.5 * (box[3] - box[1]) * scale
    )


def predicted_target(
    point: Sequence[float],
    partner_box: Sequence[float],
    image_width: float,
    image_height: float,
    inout: float = 1.0,
    partner_head_box: Sequence[float] | None = None,
    face_scale: float = FACE_SCALE,
    inout_threshold: float = INOUT_THRESHOLD,
) -> str:
    """Map a predicted gaze point onto ``partner_face``, ``partner_body`` or ``not_partner``."""
    if not (
        np.isfinite(inout)
        and inout >= inout_threshold
        and np.isfinite(point[0])
        and np.isfinite(point[1])
    ):
        return "not_partner"
    x, y = float(point[0]) * image_width, float(point[1]) * image_height
    if partner_head_box is not None:
        if _in_box(x, y, partner_head_box, face_scale):
            return "partner_face"
        return "partner_body" if _in_box(x, y, partner_box) else "not_partner"
    if not _in_box(x, y, partner_box):
        return "not_partner"
    return (
        "partner_face"
        if y <= partner_box[1] + FACE_FRACTION * (partner_box[3] - partner_box[1])
        else "partner_body"
    )


def heatmap_mass_in_box(
    heatmap: np.ndarray,
    box_px: Sequence[float],
    image_size: tuple[float, float],
    scale: float = 1.0,
) -> float:
    """Fraction of positive heatmap probability mass landing inside ``box_px``."""
    hm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, None)
    tot = float(hm.sum())
    if not np.isfinite(tot) or tot <= 0.0 or not all(np.isfinite(box_px)):
        return 0.0
    w, h = image_size
    gh, gw = hm.shape
    cx, cy = 0.5 * (box_px[0] + box_px[2]), 0.5 * (box_px[1] + box_px[3])
    hw, hh = (
        0.5 * (box_px[2] - box_px[0]) * scale,
        0.5 * (box_px[3] - box_px[1]) * scale,
    )
    x1, x2 = max(0, int(np.floor((cx - hw) / w * gw))), min(
        gw, int(np.ceil((cx + hw) / w * gw))
    )
    y1, y2 = max(0, int(np.floor((cy - hh) / h * gh))), min(
        gh, int(np.ceil((cy + hh) / h * gh))
    )
    return 0.0 if (x2 <= x1 or y2 <= y1) else float(hm[y1:y2, x1:x2].sum() / tot)


def predicted_target_from_heatmap(
    heatmap: np.ndarray,
    partner_box: Sequence[float],
    image_size: tuple[float, float],
    inout: float = 1.0,
    partner_head_box: Sequence[float] | None = None,
    face_scale: float = FACE_SCALE,
    inout_threshold: float = INOUT_THRESHOLD,
    mass_threshold: float = 0.15,
) -> str:
    """Classify target from integrated heatmap mass inside partner face/body boxes."""
    if not (np.isfinite(inout) and inout >= inout_threshold):
        return "not_partner"
    face_box, scale = (
        (partner_head_box, face_scale)
        if partner_head_box is not None
        else (
            (
                partner_box[0],
                partner_box[1],
                partner_box[2],
                partner_box[1] + FACE_FRACTION * (partner_box[3] - partner_box[1]),
            ),
            1.0,
        )
    )
    if heatmap_mass_in_box(heatmap, face_box, image_size, scale) >= mass_threshold:
        return "partner_face"
    return (
        "partner_body"
        if heatmap_mass_in_box(heatmap, partner_box, image_size, 1.0) >= mass_threshold
        else "not_partner"
    )


def score_gaze_predictions(
    labels: pd.DataFrame,
    gaze: pd.DataFrame,
    tracks: pd.DataFrame,
    image_size: tuple[int, int],
    *,
    head_boxes: pd.DataFrame | None = None,
    parent_id: int = 0,
    child_id: int = 1,
    heatmaps: np.ndarray | None = None,
    hm_keys: Sequence[str] | None = None,
    face_scale: float = FACE_SCALE,
    inout_threshold: float = INOUT_THRESHOLD,
    mass_threshold: float | None = None,
) -> dict[str, Any]:
    """Compare one model's gaze table (and optional heatmaps) with human labels."""
    w, h = image_size
    person_track = {"parent": parent_id, "child": child_id}
    gaze_map = {
        (int(r.frame_idx), int(r.track_id)): r for r in gaze.itertuples(index=False)
    }
    box_map = {
        (int(r.frame_idx), int(r.track_id)): (
            float(r.bbox_x1),
            float(r.bbox_y1),
            float(r.bbox_x2),
            float(r.bbox_y2),
        )
        for r in tracks.itertuples(index=False)
    }
    head_map = (
        {
            (int(r.frame_idx), int(r.track_id)): (
                float(r.head_x1) * w,
                float(r.head_y1) * h,
                float(r.head_x2) * w,
                float(r.head_y2) * h,
            )
            for r in head_boxes.itertuples(index=False)
        }
        if head_boxes is not None and not head_boxes.empty
        else {}
    )
    hm_idx = (
        {k: i for i, k in enumerate(hm_keys)}
        if (heatmaps is not None and hm_keys is not None and mass_threshold is not None)
        else {}
    )

    rows = []
    for lbl in labels.itertuples(index=False):
        truth = LABEL_TO_EVAL.get(lbl.target)
        if truth is None or lbl.person not in person_track:
            continue
        fidx, own = int(lbl.frame_idx), person_track[lbl.person]
        partner = child_id if own == parent_id else parent_id
        prow, pbox = gaze_map.get((fidx, own)), box_map.get((fidx, partner))
        if prow is None or pbox is None:
            continue
        pt = (float(prow.gaze_peak_x), float(prow.gaze_peak_y))
        io = float(getattr(prow, "inout_score", 1.0))
        phead = head_map.get((fidx, partner))
        hkey = f"f{fidx:06d}_t{own}"
        if hkey in hm_idx and mass_threshold is not None and heatmaps is not None:
            pred = predicted_target_from_heatmap(
                heatmaps[hm_idx[hkey]],
                pbox,
                (w, h),
                io,
                phead,
                face_scale,
                inout_threshold,
                mass_threshold,
            )
        else:
            pred = predicted_target(
                pt, pbox, w, h, io, phead, face_scale, inout_threshold
            )
        err = (
            float(np.hypot(pt[0] - lbl.point[0], pt[1] - lbl.point[1]))
            if isinstance(lbl.point, (list, tuple)) and len(lbl.point) == 2
            else np.nan
        )
        rows.append({"person": lbl.person, "truth": truth, "pred": pred, "error": err})

    tbl = pd.DataFrame(rows, columns=["person", "truth", "pred", "error"])
    if tbl.empty:
        return {"n_labels": 0}
    errs = tbl["error"].dropna()
    scores: dict[str, Any] = {
        "n_labels": int(len(tbl)),
        "target_accuracy": float((tbl["truth"] == tbl["pred"]).mean()),
        "looking_at_partner_accuracy": float(
            ((tbl["truth"] != "not_partner") == (tbl["pred"] != "not_partner")).mean()
        ),
        "n_points": int(len(errs)),
        "point_error_median": float(errs.median()) if len(errs) else None,
        "point_error_mean": float(errs.mean()) if len(errs) else None,
        "confusion": pd.crosstab(tbl["truth"], tbl["pred"]).to_dict(),
    }
    for person, grp in tbl.groupby("person"):
        scores[f"{person}_target_accuracy"] = float(
            (grp["truth"] == grp["pred"]).mean()
        )
    return scores


def calibrate_thresholds(
    labels: pd.DataFrame,
    gaze: pd.DataFrame,
    tracks: pd.DataFrame,
    image_size: tuple[int, int],
    *,
    head_boxes: pd.DataFrame | None = None,
    parent_id: int = 0,
    child_id: int = 1,
    heatmaps: np.ndarray | None = None,
    hm_keys: Sequence[str] | None = None,
    inout_grid: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
    face_scale_grid: Sequence[float] = (1.0, 1.25, 1.5, 1.75, 2.0),
    mass_grid: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """Grid-search gaze scoring thresholds to maximize target accuracy."""
    if not labels.empty and "frame_idx" in labels.columns:
        keep = set(labels["frame_idx"].dropna().astype(int).tolist())
        if not gaze.empty and "frame_idx" in gaze.columns:
            gaze = gaze[gaze["frame_idx"].isin(keep)]
        if not tracks.empty and "frame_idx" in tracks.columns:
            tracks = tracks[tracks["frame_idx"].isin(keep)]
        if head_boxes is not None and not head_boxes.empty:
            head_boxes = head_boxes[head_boxes["frame_idx"].isin(keep)]
        if heatmaps is not None and hm_keys is not None:
            want_keys = {
                f"f{fi:06d}_t{tid}" for fi in keep for tid in (parent_id, child_id)
            }
            sel = [i for i, k in enumerate(hm_keys) if str(k) in want_keys]
            heatmaps = heatmaps[sel]
            hm_keys = [hm_keys[i] for i in sel]
    masses = list(mass_grid) if mass_grid is not None else [None]
    best_key, best_params, best_scores, n_cand = (-1.0, -1.0), {}, {"n_labels": 0}, 0
    for io_t in inout_grid:
        for fs in face_scale_grid:
            for mt in masses:
                n_cand += 1
                sc = score_gaze_predictions(
                    labels,
                    gaze,
                    tracks,
                    image_size,
                    head_boxes=head_boxes,
                    parent_id=parent_id,
                    child_id=child_id,
                    heatmaps=heatmaps,
                    hm_keys=hm_keys,
                    face_scale=float(fs),
                    inout_threshold=float(io_t),
                    mass_threshold=mt,
                )
                key = (
                    sc.get("target_accuracy", -1.0),
                    sc.get("looking_at_partner_accuracy", -1.0),
                )
                if key > best_key:
                    best_key, best_scores = key, sc
                    best_params = {
                        "inout_threshold": float(io_t),
                        "face_scale": float(fs),
                        "mass_threshold": mt,
                    }
    return {
        "best_params": best_params,
        "best_scores": best_scores,
        "n_candidates": n_cand,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    from gaze_analysis.config import frame_image_size, load_session_config
    from gaze_analysis.head_bbox import extract_head_bboxes
    from portal.gaze_labels import load_gaze_labels

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--camera-dir", required=True, type=Path)
    p.add_argument("--gaze", nargs="+", default=["gaze_heatmap.csv"])
    p.add_argument("--tracks", default="tracks_2d_smooth.csv")
    p.add_argument("--pose", default=None, type=str)
    p.add_argument("--gaze-npz", default=None, type=str)
    p.add_argument("--session-config", default=None, type=str)
    p.add_argument("--camera-id", default="camera_a", type=str)
    p.add_argument("--mass-threshold", default=None, type=float)
    p.add_argument("--calibrate", action="store_true")
    args = p.parse_args(argv)

    labels = pd.DataFrame(load_gaze_labels(args.camera_dir))
    if labels.empty:
        raise SystemExit(f"No gaze labels saved yet in {args.camera_dir}")
    tracks = pd.read_csv(args.camera_dir / args.tracks)
    img_size = frame_image_size(args.camera_dir, (854, 480))
    pid, cid = 0, 1
    if args.session_config:
        m = load_session_config(args.session_config).get_camera_mapping(args.camera_id)
        pid, cid = m.parent_track_id, m.child_track_id
    heads = (
        extract_head_bboxes(pd.read_csv(args.camera_dir / args.pose), tracks, *img_size)
        if args.pose
        else None
    )
    hms, keys = (None, None)
    if args.gaze_npz and (args.camera_dir / args.gaze_npz).exists():
        npz = np.load(args.camera_dir / args.gaze_npz)
        hms, keys = npz["heatmaps"], list(npz["keys"])
    results = {}
    for name in args.gaze:
        gaze = pd.read_csv(args.camera_dir / name)
        kw: dict[str, Any] = dict(
            head_boxes=heads, parent_id=pid, child_id=cid, heatmaps=hms, hm_keys=keys
        )
        results[name] = (
            calibrate_thresholds(
                labels,
                gaze,
                tracks,
                img_size,
                **kw,
                mass_grid=(0.05, 0.1, 0.15, 0.25, 0.35) if hms is not None else None,
            )
            if args.calibrate
            else score_gaze_predictions(
                labels, gaze, tracks, img_size, **kw, mass_threshold=args.mass_threshold
            )
        )
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()

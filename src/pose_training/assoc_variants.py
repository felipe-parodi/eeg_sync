"""Tracking / identity-association variants scored by ``pose_training.bench``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from pose_training.bench import (
    AnchorGold,
    BenchCamera,
    DetCache,
    box_iou,
    nearest_frame_idx,
    register,
)
from video_analysis.track_filter import AnchorAnnotation, _roles_from_user_anchors
from video_inference.ultralytics_runner import _assign_output_track_slot, _greedy_nms

ROLE_NAMES = {0: "parent", 1: "child"}
_TRACK_COLS = [
    "frame_idx",
    "timestamp_s",
    "track_id",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "conf",
    "det_row",
]
_RENAME = {
    "bbox_x1": "x1",
    "bbox_y1": "y1",
    "bbox_x2": "x2",
    "bbox_y2": "y2",
    "track_confidence": "conf",
}


def anchors_to_filter_json(
    tracks: pd.DataFrame, fit: Sequence[AnchorGold], min_iou: float = 0.5
) -> list[AnchorAnnotation]:
    """Translate box-level anchors into track-id anchors for ``tracks``."""
    times = tracks.drop_duplicates("frame_idx")[["frame_idx", "timestamp_s"]]
    t_arr = times["timestamp_s"].to_numpy(dtype=float)
    f_arr = times["frame_idx"].to_numpy()
    out: list[AnchorAnnotation] = []
    for g in fit:
        fi = nearest_frame_idx(t_arr, f_arr, g.timestamp_s, 0.05)
        if fi is None:
            continue
        frame = tracks[tracks["frame_idx"] == fi]
        ids: dict[str, int | None] = {}
        for role, gb in (("parent", g.parent_box), ("child", g.child_box)):
            best, biou = None, min_iou
            for r in frame.itertuples(index=False):
                iou = box_iou((r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2), gb)
                if iou >= biou:
                    best, biou = int(r.track_id), iou
            ids[role] = best
        p_id, c_id = ids["parent"], ids["child"]
        if p_id is not None and c_id is not None and p_id != c_id:
            out.append(AnchorAnnotation(fi, p_id, c_id))
    return out


def nearest_anchor_roles(
    tracks: pd.DataFrame, anchors: Sequence[AnchorAnnotation]
) -> pd.DataFrame:
    """Deployed role logic: each row takes the role of the nearest anchor's id."""
    roles = _roles_from_user_anchors(tracks, list(anchors))
    kept = tracks[roles.notna()].copy()
    kept["role"] = roles[roles.notna()].astype(int).map(ROLE_NAMES).to_numpy()
    return kept.rename(columns=_RENAME)


def run_track_filter(
    camera: BenchCamera, anchors: Sequence[AnchorAnnotation]
) -> pd.DataFrame:
    """Apply the deployed nearest-anchor role assignment to deployed tracks."""
    tracks = pd.read_csv(camera.camera_dir / "tracks_2d.csv")
    return nearest_anchor_roles(tracks, anchors)


class _NoCMC:
    def apply(self, img: np.ndarray, dets: np.ndarray | None = None) -> np.ndarray:
        return np.eye(2, 3)


def _infer_frame_rate(timestamps: np.ndarray, default: int = 5) -> int:
    dts = np.diff(timestamps)
    pos = dts[(dts > 0.0) & (dts < 2.0)]
    return max(1, int(round(1.0 / float(np.median(pos))))) if len(pos) else default


def botsort_tracks(
    cache: DetCache,
    conf_min: float,
    greedy_nms_iou: float | None,
    top_k_before: int | None,
    top_k_after: int | None,
    track_buffer: int,
    new_track_thresh: float,
    track_low_thresh: float = 0.1,
    recycle_slots: bool = True,
) -> pd.DataFrame:
    """Run boxmot BoT-SORT over cached detections and embeddings."""
    from boxmot.trackers.botsort.botsort import BotSort

    tracker = BotSort(
        reid_model=None,
        with_reid=True,
        track_buffer=track_buffer,
        frame_rate=_infer_frame_rate(cache.timestamp_s),
        new_track_thresh=new_track_thresh,
        track_low_thresh=track_low_thresh,
        cmc_method="ecc",
    )
    tracker.cmc = _NoCMC()
    w, h = cache.image_size
    dummy = np.zeros((h, w, 3), np.uint8)
    s2o, o2s, last_seen = {}, {}, {}
    rows: list[dict[str, Any]] = []
    for i in range(cache.n_frames):
        sl = cache.frame_dets(i)
        idx = np.arange(sl.start, sl.stop)
        idx = idx[cache.conf[idx] >= conf_min]
        idx = idx[np.argsort(-cache.conf[idx])]
        if greedy_nms_iou is not None and len(idx):
            idx = np.asarray(_greedy_nms(idx, cache.boxes, cache.conf, greedy_nms_iou))
        if top_k_before is not None:
            idx = idx[:top_k_before]
        dets = np.zeros((len(idx), 6), np.float32)
        if len(idx):
            dets[:, :4], dets[:, 4] = cache.boxes[idx], cache.conf[idx]
        embs = (
            cache.embeddings[idx]
            if len(idx)
            else np.zeros((0, cache.embeddings.shape[1]))
        )
        out = tracker.update(dets, dummy, embs)
        pairs = (
            zip(np.asarray(out.id).tolist(), np.asarray(out.det_ind).tolist())
            if out is not None and len(out)
            else ()
        )
        tracked = sorted(
            (
                (float(dets[int(d), 4]), int(t), int(idx[int(d)]))
                for t, d in pairs
                if 0 <= int(d) < len(idx)
            ),
            reverse=True,
        )[:top_k_after]
        active: set[int] = set()
        fi = int(cache.frame_idx[i])
        for conf, tid, row in tracked:
            oid = (
                _assign_output_track_slot(tid, fi, 2, s2o, o2s, last_seen, active)
                if recycle_slots
                else tid
            )
            b = cache.boxes[row]
            rows.append(
                {
                    "frame_idx": fi,
                    "timestamp_s": float(cache.timestamp_s[i]),
                    "track_id": oid,
                    "bbox_x1": float(b[0]),
                    "bbox_y1": float(b[1]),
                    "bbox_x2": float(b[2]),
                    "bbox_y2": float(b[3]),
                    "conf": conf,
                    "det_row": row,
                }
            )
    return pd.DataFrame(rows, columns=_TRACK_COLS)


@register("botsort_deployed_cfg")
def botsort_deployed_cfg(cache: DetCache, fit: Sequence[AnchorGold]) -> pd.DataFrame:
    """Deployed BoT-SORT configuration replayed from the cache."""
    tracks = botsort_tracks(cache, 0.3, 0.45, 2, None, 12, 0.6)
    return nearest_anchor_roles(tracks, anchors_to_filter_json(tracks, fit))


@register("botsort_fixed")
def botsort_fixed(cache: DetCache, fit: Sequence[AnchorGold]) -> pd.DataFrame:
    """Corrected BoT-SORT config: long buffer, low new-track threshold, no extra NMS."""
    tracks = botsort_tracks(cache, 0.1, None, None, 2, 300, 0.35)
    return nearest_anchor_roles(tracks, anchors_to_filter_json(tracks, fit))


def cache_to_frames(cache: DetCache, conf_min: float = 0.0) -> list:
    """Convert a detection cache into ``offline_assoc.FrameDetections``."""
    return cache.to_frames(conf_min)


def offline_variant(
    cache: DetCache, fit: Sequence[AnchorGold], **overrides: Any
) -> pd.DataFrame:
    """Run offline association with ``AssocConfig`` overrides."""
    from video_inference.offline_assoc import (
        AnchorBoxes,
        AssocConfig,
        associate_two_people,
    )

    cfg = AssocConfig(**overrides)
    anchors = [AnchorBoxes(g.timestamp_s, g.parent_box, g.child_box) for g in fit]
    return associate_two_people(cache_to_frames(cache, cfg.conf_min), anchors, cfg)


_OFFLINE_PRESETS: dict[str, dict[str, Any]] = {
    "offline": {},
    "offline_t20": {"track_conf": 0.2},
    "offline_t25": {"track_conf": 0.25},
    "offline_t40": {"track_conf": 0.4},
    "offline_c10": {"conf_min": 0.1},
    "offline_c10_def": {"conf_min": 0.1},
    "offline_c15_def": {"conf_min": 0.15},
    "offline_nofill": {"fill_iou": 2.0},
    "offline_cp5": {"change_threshold": 5.0},
    "offline_cpoff": {"change_threshold": 1e9},
    "offline_local": {"anchor_force_s": 2.0},
    "offline_local_cpoff": {"anchor_force_s": 2.0, "change_threshold": 1e9},
    "offline_local_cp5": {"anchor_force_s": 2.0, "change_threshold": 5.0},
    "offline_local10_cpoff": {"anchor_force_s": 10.0, "change_threshold": 1e9},
    "offline_local30_cpoff": {"anchor_force_s": 30.0, "change_threshold": 1e9},
    "offline_local60_cpoff": {"anchor_force_s": 60.0, "change_threshold": 1e9},
    "offline_cd0": {"cooccur_discount": 0.0},
    "offline_cd08": {"cooccur_discount": 0.8},
    "offline_cd1_r3": {"chain_rounds": 3},
    "offline_jump2": {"jump_max": 2.0},
    "offline_jump2p5": {"jump_max": 2.0, "jump_penalty": 5.0},
    "offline_nojump": {"jump_penalty": 0.0},
    "offline_norescue": {"rescue_conf": 2.0},
    "offline_rescue35": {"rescue_conf": 0.35},
}

register("offline_noanchor")(lambda c, _f: offline_variant(c, []))
for _name, _kw in _OFFLINE_PRESETS.items():
    register(_name)(lambda c, f, kw=_kw: offline_variant(c, f, **kw))

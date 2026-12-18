"""N-way teacher fusion: optimal box clustering + calibrated per-keypoint vote."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import norm_frame_path
from .boxes import box_iou
from .pose_sanity import CleanConfig, clean_frame

DATA = TRAINING_DATA_DIR
DEFAULT_XPOSE = DATA / "pseudo_labels_raw.json"
DEFAULT_VITPOSE = DATA / "pseudo_labels_vitpose.json"
DEFAULT_RTMPOSE = DATA / "pseudo_labels_rtmpose.json"
DEFAULT_SAPIENS = DATA / "pseudo_labels_sapiens.json"
DEFAULT_OUTPUT = DATA / "pseudo_labels_fused4.json"


@dataclass
class FuseMultiConfig:
    """Configuration for N-way teacher fusion."""

    match_iou: float = 0.4
    max_persons: int = 4
    conf_floor: float = 0.3
    agree_frac: float = 0.07
    agree_boost: float = 1.1
    single_vote_conf: float = 0.25
    disagree_conf: float = 0.25
    clean: bool = True


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def cluster_persons(
    persons_by_teacher: List[List[Dict[str, Any]]], match_iou: float
) -> List[List[Optional[Dict[str, Any]]]]:
    """Group same-person detections across teachers via optimal max-IoU assignment."""
    n = len(persons_by_teacher)
    clusters: List[Dict[str, Any]] = []
    for t, plist in enumerate(persons_by_teacher):
        ordered = sorted(plist, key=lambda p: p["box_conf"], reverse=True)
        matched: set[int] = set()
        if clusters and ordered:
            mat = np.array(
                [
                    [box_iou(p["bbox_xyxy"], c["rep_box"]) for c in clusters]
                    for p in ordered
                ],
                dtype=float,
            )
            for r, c in zip(*linear_sum_assignment(-mat)):
                if mat[r, c] >= match_iou:
                    clusters[c]["members"][t] = ordered[r]
                    matched.add(int(r))
        for i, p in enumerate(ordered):
            if i not in matched:
                clusters.append({"rep_box": p["bbox_xyxy"], "members": {t: p}})
    return [[c["members"].get(t) for t in range(n)] for c in clusters]


def vote_keypoint(
    candidates: List[List[float]], agree_dist: float, cfg: FuseMultiConfig
) -> List[float]:
    """Decide one keypoint by majority vote with calibrated [0, 1] confidences."""
    if not candidates:
        return [0.0, 0.0, 0.0]
    clipped = [[c[0], c[1], _clip01(c[2])] for c in candidates]
    if len(clipped) == 1:
        x, y, c = clipped[0]
        return [x, y, c * cfg.single_vote_conf]
    groups = [
        [c for c in clipped if hypot(c[0] - a[0], c[1] - a[1]) <= agree_dist]
        for a in clipped
    ]
    best = max(groups, key=lambda g: (len(g), sum(c[2] for c in g)))
    if len(best) >= 2:
        bids = {id(c) for c in best}
        tie = any(
            len(g) == len(best) and bids.isdisjoint(id(c) for c in g) for g in groups
        )
        w = sum(c[2] for c in best)
        x = sum(c[0] * c[2] for c in best) / max(w, 1e-9)
        y = sum(c[1] * c[2] for c in best) / max(w, 1e-9)
        mc = w / len(best)
        return [x, y, mc * cfg.disagree_conf if tie else min(1.0, mc * cfg.agree_boost)]
    top = max(clipped, key=lambda c: c[2])
    return [top[0], top[1], top[2] * cfg.disagree_conf]


def fuse_cluster(
    cluster: List[Optional[Dict[str, Any]]],
    cfg: FuseMultiConfig,
    det_teacher_mask: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Fuse one matched cluster into a single person via per-keypoint voting."""
    present = [(i, p) for i, p in enumerate(cluster) if p is not None]
    people = [p for _, p in present]
    box = [sum(p["bbox_xyxy"][i] for p in people) / len(people) for i in range(4)]
    dist = cfg.agree_frac * (hypot(box[2] - box[0], box[3] - box[1]) + 1e-6)
    kpts = [
        vote_keypoint(
            [
                [
                    p["keypoints"][k][0],
                    p["keypoints"][k][1],
                    _clip01(p["keypoints"][k][2]),
                ]
                for p in people
                if _clip01(p["keypoints"][k][2]) >= cfg.conf_floor
            ],
            dist,
            cfg,
        )
        for k in range(17)
    ]
    det_c = [
        _clip01(p["box_conf"])
        for i, p in present
        if p.get("box_conf_source") != "kpt_mean"
        and (det_teacher_mask is None or det_teacher_mask[i])
    ]
    confs = det_c or [_clip01(p["box_conf"]) for p in people]
    return {
        "bbox_xyxy": box,
        "box_conf": sum(confs) / len(confs),
        "keypoints": kpts,
        "n_teachers": len(people),
    }


def fuse_frame(
    persons_by_teacher: List[List[Dict[str, Any]]],
    width: int,
    height: int,
    cfg: FuseMultiConfig,
    det_teacher_mask: Optional[Sequence[bool]] = None,
) -> List[Dict[str, Any]]:
    """Cluster, vote-fuse, cap, and lightly clean one frame's persons."""
    clusters = cluster_persons(persons_by_teacher, cfg.match_iou)
    fused = [fuse_cluster(c, cfg, det_teacher_mask) for c in clusters]
    fused.sort(key=lambda p: (p["n_teachers"], p["box_conf"]), reverse=True)
    fused = fused[: cfg.max_persons]
    return clean_frame(fused, width, height, CleanConfig()) if cfg.clean else fused


def index_frames_by_path(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Index a payload's frames by normalized resolved path."""
    return {norm_frame_path(f["frame_path"]): f for f in payload["frames"]}


def write_fused_payload(out_path: Path, payload: Dict[str, Any]) -> None:
    """Write fused label payload JSON, creating parent directories if needed."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def fuse_label_files(
    payloads: List[Dict[str, Any]], cfg: FuseMultiConfig
) -> Dict[str, Any]:
    """Fuse per-teacher payloads (keyed by resolved frame path) into one set."""
    if not payloads:
        raise ValueError("No teacher label payloads provided.")
    by_path = [index_frames_by_path(p) for p in payloads]
    det_mask = ["rtmpose" not in str(p.get("teacher", "")).lower() for p in payloads]
    frames: List[Dict[str, Any]] = []
    for f in payloads[0]["frames"]:
        key = norm_frame_path(f["frame_path"])
        pbt = [idx.get(key, {"persons": []})["persons"] for idx in by_path]
        w, h = f.get("width"), f.get("height")
        ps = fuse_frame(pbt, int(w), int(h), cfg, det_mask) if w and h else []
        frames.append({**f, "persons": ps})
    return {
        "teacher": f"fused{len(payloads)}",
        "fuse_config": vars(cfg),
        "frames": frames,
    }


def summarize(payload: Dict[str, Any]) -> str:
    """Summarize fused frame counts and per-vote-count instance breakdown."""
    frames = payload["frames"]
    votes: Dict[int, int] = {}
    for f in frames:
        for p in f["persons"]:
            v = p.get("n_teachers", 0)
            votes[v] = votes.get(v, 0) + 1
    return (
        f"Frames: {len(frames)}; instances: {sum(votes.values())}; "
        f"instances by #teachers-agreeing: {dict(sorted(votes.items()))}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="N-way teacher fusion.")
    for name, default in (
        ("--xpose", DEFAULT_XPOSE),
        ("--vitpose", DEFAULT_VITPOSE),
        ("--rtmpose", DEFAULT_RTMPOSE),
        ("--sapiens", DEFAULT_SAPIENS),
        ("--output", DEFAULT_OUTPUT),
    ):
        p.add_argument(name, default=str(default), type=str)
    p.add_argument("--match-iou", default=0.4, type=float)
    p.add_argument("--max-persons", default=4, type=int)
    return p


def main() -> None:
    a = build_arg_parser().parse_args()
    cfg = FuseMultiConfig(match_iou=a.match_iou, max_persons=a.max_persons)
    paths = [p for p in (a.xpose, a.vitpose, a.rtmpose, a.sapiens) if Path(p).exists()]
    if not paths:
        raise FileNotFoundError("No teacher label JSON files found to fuse.")
    payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    fused = fuse_label_files(payloads, cfg)
    write_fused_payload(Path(a.output), fused)
    print(
        f"Wrote fused labels ({len(payloads)} teachers): {a.output}\n{summarize(fused)}"
    )


if __name__ == "__main__":
    main()

"""3-way teacher fusion: box-to-box matching + per-keypoint majority vote.

Each physical person is matched across the three teachers (yolo11x-pose,
ViTPose, RTMPose) by box IoU, then every keypoint is decided by a vote: where
>=2 independent teachers agree (within a fraction of body size) the consensus
is kept with boosted confidence; a lone or disagreeing keypoint is kept only at
reduced confidence so the downstream filters can drop it. Because the vote does
the denoising, the fragile geometry cleaning becomes a light final pass.

Output uses the shared ``pseudo_labels_raw.json`` schema, so ``dataset.py``
consumes it unchanged.
"""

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
    single_vote_conf: float = 0.6
    disagree_conf: float = 0.5
    clean: bool = True


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU between two xyxy boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _clip_conf(value: float) -> float:
    """Clip raw teacher confidence/heatmap score to [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


def _cluster_rep_box(members: Dict[int, Dict[str, Any]]) -> List[float]:
    """Mean bounding box across all teachers currently in a cluster."""
    present = list(members.values())
    return [
        sum(person["bbox_xyxy"][i] for person in present) / len(present)
        for i in range(4)
    ]


def cluster_persons(
    persons_by_teacher: List[List[Dict[str, Any]]], match_iou: float
) -> List[List[Optional[Dict[str, Any]]]]:
    """Group persons that refer to the same physical body across teachers.

    Uses optimal 1-to-1 Hungarian assignment (``linear_sum_assignment``) per
    teacher against existing clusters, maximizing total IoU among pairs with
    ``IoU >= match_iou``. Unmatched detections start new clusters, guaranteeing
    at most one person per teacher per cluster.

    Returns a list of clusters; each cluster is a list with one slot per
    teacher holding that teacher's person (or None if it did not detect them).
    """
    n = len(persons_by_teacher)
    clusters: List[Dict[str, Any]] = []
    for teacher, plist in enumerate(persons_by_teacher):
        if not plist:
            continue
        if not clusters:
            for person in plist:
                clusters.append(
                    {"rep_box": list(person["bbox_xyxy"]), "members": {teacher: person}}
                )
            continue

        n_clusters = len(clusters)
        n_dets = len(plist)
        iou_mat = np.zeros((n_clusters, n_dets), dtype=float)
        cost_mat = np.zeros((n_clusters, n_dets), dtype=float)
        for ci, cluster in enumerate(clusters):
            rep_box = cluster["rep_box"]
            for di, person in enumerate(plist):
                iou = box_iou(person["bbox_xyxy"], rep_box)
                iou_mat[ci, di] = iou
                if iou >= match_iou:
                    cost_mat[ci, di] = -(iou + 1e-9)

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        matched_dets: set[int] = set()
        for ci, di in zip(row_ind, col_ind):
            if iou_mat[ci, di] >= match_iou:
                clusters[ci]["members"][teacher] = plist[di]
                clusters[ci]["rep_box"] = _cluster_rep_box(clusters[ci]["members"])
                matched_dets.add(int(di))

        for di, person in enumerate(plist):
            if di not in matched_dets:
                clusters.append(
                    {"rep_box": list(person["bbox_xyxy"]), "members": {teacher: person}}
                )
    return [[cluster["members"].get(t) for t in range(n)] for cluster in clusters]


def vote_keypoint(
    candidates: List[List[float]], agree_dist: float, cfg: FuseMultiConfig
) -> List[float]:
    """Decide one keypoint by majority vote across teacher candidates.

    Candidate confidences are clipped to ``[0, 1]`` so uncalibrated heatmap
    peaks (>1.0) do not distort weights. Equal-size clusters break ties by
    total confidence; genuine split ties (two disjoint clusters of equal max
    size, e.g. 2-vs-2) are penalized with ``cfg.disagree_conf`` instead of
    receiving a consensus boost.

    Args:
        candidates: List of [x, y, conf] from teachers that are confident here.
        agree_dist: Distance (px) within which two candidates "agree".
        cfg: Fusion config.

    Returns:
        Fused [x, y, conf]. Consensus of an agreeing majority is boosted; a lone
        or disagreeing/split keypoint is kept at reduced confidence.
    """
    if not candidates:
        return [0.0, 0.0, 0.0]
    norm = [[float(c[0]), float(c[1]), _clip_conf(c[2])] for c in candidates]
    if len(norm) == 1:
        x, y, conf = norm[0]
        return [x, y, conf * cfg.single_vote_conf]

    groups: List[tuple[frozenset[int], List[List[float]], float]] = []
    for anchor in norm:
        member_indices = frozenset(
            idx
            for idx, c in enumerate(norm)
            if hypot(c[0] - anchor[0], c[1] - anchor[1]) <= agree_dist
        )
        agreeing = [norm[idx] for idx in sorted(member_indices)]
        conf_sum = sum(c[2] for c in agreeing)
        groups.append((member_indices, agreeing, conf_sum))

    best_indices, best, best_weight = max(groups, key=lambda g: (len(g[1]), g[2]))
    if len(best) >= 2:
        has_disjoint_tie = any(
            len(other) == len(best) and other_idx.isdisjoint(best_indices)
            for other_idx, other, _ in groups
        )
        if best_weight > 0.0:
            x = sum(c[0] * c[2] for c in best) / best_weight
            y = sum(c[1] * c[2] for c in best) / best_weight
        else:
            x = sum(c[0] for c in best) / len(best)
            y = sum(c[1] for c in best) / len(best)
        mean_conf = best_weight / len(best)
        scale = cfg.disagree_conf if has_disjoint_tie else cfg.agree_boost
        conf = min(1.0, mean_conf * scale)
        return [x, y, conf]

    strongest = max(norm, key=lambda c: c[2])
    return [strongest[0], strongest[1], strongest[2] * cfg.disagree_conf]


def fuse_cluster(
    cluster: List[Optional[Dict[str, Any]]], cfg: FuseMultiConfig
) -> Dict[str, Any]:
    """Fuse one matched cluster into a single person via per-keypoint voting."""
    present = [person for person in cluster if person is not None]
    box = [
        sum(person["bbox_xyxy"][i] for person in present) / len(present)
        for i in range(4)
    ]
    box_diag = hypot(box[2] - box[0], box[3] - box[1]) + 1e-6
    agree_dist = cfg.agree_frac * box_diag
    keypoints: List[List[float]] = []
    for k in range(17):
        candidates = [
            [
                float(person["keypoints"][k][0]),
                float(person["keypoints"][k][1]),
                _clip_conf(person["keypoints"][k][2]),
            ]
            for person in present
            if _clip_conf(person["keypoints"][k][2]) >= cfg.conf_floor
        ]
        keypoints.append(vote_keypoint(candidates, agree_dist, cfg))
    # Use the highest calibrated detector box_conf across agreeing teachers so
    # mean-keypoint proxy scores (e.g. RTMPose on occluded children) do not
    # dilute a high-confidence multi-teacher detection below export threshold.
    box_conf = max(_clip_conf(person["box_conf"]) for person in present)
    return {
        "bbox_xyxy": box,
        "box_conf": box_conf,
        "keypoints": keypoints,
        "n_teachers": len(present),
    }


def fuse_frame(
    persons_by_teacher: List[List[Dict[str, Any]]],
    width: int,
    height: int,
    cfg: FuseMultiConfig,
) -> List[Dict[str, Any]]:
    """Cluster, vote-fuse, cap, and lightly clean one frame's persons."""
    clusters = cluster_persons(persons_by_teacher, cfg.match_iou)
    fused = [fuse_cluster(cluster, cfg) for cluster in clusters]
    # Prefer people more teachers agreed on, then higher confidence.
    fused.sort(key=lambda p: (p["n_teachers"], p["box_conf"]), reverse=True)
    fused = fused[: cfg.max_persons]
    if cfg.clean:
        fused = clean_frame(fused, width, height, CleanConfig())
    return fused


def _normalize_frame_key(frame_path: str) -> str:
    """Normalize slash conventions so cross-OS frame path keys match."""
    return frame_path.replace("\\", "/")


def fuse_label_files(
    payloads: List[Dict[str, Any]], cfg: FuseMultiConfig
) -> Dict[str, Any]:
    """Fuse the per-teacher payloads (keyed by frame path) into one set."""
    if not payloads:
        raise ValueError("At least one teacher payload is required for fusion.")
    by_path = [
        {_normalize_frame_key(f["frame_path"]): f for f in payload["frames"]}
        for payload in payloads
    ]
    base = payloads[0]["frames"]
    frames: List[Dict[str, Any]] = []
    for frame in base:
        key = _normalize_frame_key(frame["frame_path"])
        persons_by_teacher = [
            indexed.get(key, {"persons": []})["persons"] for indexed in by_path
        ]
        fused = fuse_frame(
            persons_by_teacher, int(frame["width"]), int(frame["height"]), cfg
        )
        frames.append({**frame, "persons": fused})
    return {
        "teacher": f"fused{len(payloads)}",
        "fuse_config": vars(cfg),
        "frames": frames,
    }


def summarize(payload: Dict[str, Any]) -> str:
    frames = payload["frames"]
    instances = sum(len(f["persons"]) for f in frames)
    by_votes: Dict[int, int] = {}
    for f in frames:
        for p in f["persons"]:
            by_votes[p.get("n_teachers", 0)] = (
                by_votes.get(p.get("n_teachers", 0), 0) + 1
            )
    return (
        f"Frames: {len(frames)}; instances: {instances}; "
        f"instances by #teachers-agreeing: {dict(sorted(by_votes.items()))}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="N-way teacher fusion (any teacher file that exists is used)."
    )
    parser.add_argument("--xpose", default=str(DEFAULT_XPOSE), type=str)
    parser.add_argument("--vitpose", default=str(DEFAULT_VITPOSE), type=str)
    parser.add_argument("--rtmpose", default=str(DEFAULT_RTMPOSE), type=str)
    parser.add_argument("--sapiens", default=str(DEFAULT_SAPIENS), type=str)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), type=str)
    parser.add_argument("--match-iou", default=0.4, type=float)
    parser.add_argument("--max-persons", default=4, type=int)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = FuseMultiConfig(match_iou=args.match_iou, max_persons=args.max_persons)
    teacher_paths = [
        p
        for p in (args.xpose, args.vitpose, args.rtmpose, args.sapiens)
        if Path(p).exists()
    ]
    if not teacher_paths:
        raise FileNotFoundError("No teacher pseudo-label JSON files found to fuse.")
    payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in teacher_paths]
    fused = fuse_label_files(payloads, cfg)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fused, indent=2), encoding="utf-8")
    print(f"Wrote fused labels ({len(payloads)} teachers): {args.output}")
    print(summarize(fused))


if __name__ == "__main__":
    main()

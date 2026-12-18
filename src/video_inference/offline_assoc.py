"""Offline two-identity association for parent/child pose tracking."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from video_inference.schema import REQUIRED_POSE_COLUMNS, REQUIRED_TRACK_COLUMNS
from video_inference.tracking import box_iou_matrix

COCO_SIGMAS = np.fromstring(
    "0.026 0.025 0.025 0.035 0.035 0.079 0.079 0.072 0.072 "
    "0.062 0.062 0.107 0.107 0.087 0.087 0.089 0.089",
    sep=" ",
)
ROLES = ("parent", "child")
ROLE_TRACK_ID = {"parent": 0, "child": 1}
TRACK_COLUMNS, POSE_COLUMNS = REQUIRED_TRACK_COLUMNS, REQUIRED_POSE_COLUMNS
OUTPUT_COLUMNS = "frame_idx timestamp_s role x1 y1 x2 y2 conf det_index filled".split()
SizeModel = tuple[float, float, float, float]


@dataclass
class AssocConfig:
    """Tunable parameters for :func:`associate_two_people`."""

    conf_min: float = 0.05
    track_conf: float = 0.3
    dedup_oks: float = 0.5
    dedup_iou: float = 0.8
    link_iou: float = 0.3
    link_app_weight: float = 0.5
    ambiguity_margin: float = 0.1
    max_gap_s: float = 0.75
    min_faint_s: float = 1.0
    overlap_tol: int = 2
    max_overlap_frac: float = 0.3
    app_scale: float = 15.0
    size_weight: float = 0.5
    evidence_weight: float = 0.5
    continuity_bonus: float = 3.0
    jump_window_s: float = 1.0
    jump_max: float = 1.0
    jump_penalty: float = 20.0
    chain_rounds: int = 2
    cooccur_discount: float = 0.8
    rescue_conf: float = 0.5
    change_window: int = 18
    change_threshold: float | None = None
    anchor_force_s: float | None = 10.0
    continuity_gap_s: float = 1.5
    anchor_iou: float = 0.5
    static_min_s: float = 10.0
    static_max_conf: float = 0.35
    static_max_motion: float = 0.03
    fill_max_gap_s: float = 3.0
    fill_iou: float = 0.4
    proto_k: int = 3
    proto_top_k: int = 3
    clutter_min_person_prob: float = 0.35


@dataclass
class FrameDetections:
    frame_idx: int
    timestamp_s: float
    boxes: np.ndarray
    conf: np.ndarray
    keypoints: np.ndarray
    embeddings: np.ndarray


@dataclass
class AnchorBoxes:
    timestamp_s: float
    parent_box: tuple[float, float, float, float]
    child_box: tuple[float, float, float, float]


@dataclass
class Tracklet:
    frames: list[int] = field(default_factory=list)
    dets: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    confs: list[float] = field(default_factory=list)
    embs: list[np.ndarray] = field(default_factory=list)
    last_t: float = 0.0

    def add(
        self,
        pos: int,
        det: int,
        box: np.ndarray,
        conf: float,
        emb: np.ndarray,
        t: float,
    ) -> None:
        self.frames.append(pos)
        self.dets.append(det)
        self.boxes.append(box)
        self.confs.append(conf)
        self.embs.append(emb)
        self.last_t = t

    @property
    def weight(self) -> float:
        return float(sum(self.confs))

    def mean_conf(self) -> float:
        return float(np.mean(self.confs))

    def mean_emb(self) -> np.ndarray:
        e = np.average(
            np.asarray(self.embs), axis=0, weights=np.asarray(self.confs) + 1e-6
        )
        return e / (np.linalg.norm(e) + 1e-12)

    def running_emb(self, n: int = 5) -> np.ndarray:
        e = np.mean(np.asarray(self.embs[-n:]), axis=0)
        return e / (np.linalg.norm(e) + 1e-12)

    def median_height(self) -> float:
        return float(np.median([b[3] - b[1] for b in self.boxes]))

    def split(
        self, at_pos: int, times: np.ndarray | None = None
    ) -> tuple[Tracklet, Tracklet]:
        a, b = Tracklet(), Tracklet()
        for i, pos in enumerate(self.frames):
            t_val = float(times[pos]) if times is not None else self.last_t
            (a if pos < at_pos else b).add(
                pos, self.dets[i], self.boxes[i], self.confs[i], self.embs[i], t_val
            )
        return a, b


def keypoint_similarity(
    a: np.ndarray, b: np.ndarray, scale: float, vis_thresh: float = 0.3
) -> float:
    """OKS-style similarity of two COCO-17 skeletons in ``[0, 1]`` (or ``nan``)."""
    vis = (a[:, 2] > vis_thresh) & (b[:, 2] > vis_thresh)
    if vis.sum() < 3 or scale <= 0:
        return float("nan")
    d2 = np.sum((a[vis, :2] - b[vis, :2]) ** 2, axis=1)
    return float(np.mean(np.exp(-d2 / (2 * scale**2 * (2 * COCO_SIGMAS[vis]) ** 2))))


def dedup_frame(frame: FrameDetections, cfg: AssocConfig) -> np.ndarray:
    """Return non-duplicate detection indices using box IoU and keypoint OKS."""
    order = np.argsort(-frame.conf)
    order = order[frame.conf[order] >= cfg.conf_min]
    iou = box_iou_matrix(frame.boxes, frame.boxes)
    keep: list[int] = []
    for j in order:
        if any(
            iou[i, j] > cfg.dedup_iou
            or (
                not np.isnan(
                    oks := keypoint_similarity(
                        frame.keypoints[i],
                        frame.keypoints[j],
                        float(
                            np.sqrt(
                                max(
                                    (frame.boxes[i][2] - frame.boxes[i][0])
                                    * (frame.boxes[i][3] - frame.boxes[i][1]),
                                    1.0,
                                )
                            )
                        ),
                    )
                )
                and oks > cfg.dedup_oks
            )
            for i in keep
        ):
            continue
        keep.append(int(j))
    return np.asarray(keep, dtype=int)


def build_tracklets(
    frames: Sequence[FrameDetections],
    cfg: AssocConfig,
    candidates: Sequence[np.ndarray] | None = None,
) -> list[Tracklet]:
    """Link per-frame detections into conservative, ambiguity-breaking tracklets."""
    finished: list[Tracklet] = []
    active: list[Tracklet] = []
    for pos, frame in enumerate(frames):
        t = frame.timestamp_s
        still = []
        for tr in active:
            (
                still if 0.0 <= t - tr.last_t <= cfg.max_gap_s + 1e-6 else finished
            ).append(tr)
        active = still
        cand = (
            dedup_frame(frame, cfg)
            if candidates is None
            else np.asarray(candidates[pos])
        )
        matched, ended = set(), set()
        if active and len(cand):
            iou = box_iou_matrix(
                np.asarray([tr.boxes[-1] for tr in active]), frame.boxes[cand]
            )
            app = np.nan_to_num(
                np.asarray([tr.running_emb() for tr in active])
                @ frame.embeddings[cand].T,
                nan=0.0,
            )
            valid = iou >= cfg.link_iou
            cost = np.where(valid, (1 - iou) + cfg.link_app_weight * (1 - app), 1e6)
            for r, c in zip(*linear_sum_assignment(cost)):
                if not valid[r, c]:
                    continue
                if (
                    np.delete(cost[r], c).min(initial=1e6)
                    < cost[r, c] + cfg.ambiguity_margin
                    or np.delete(cost[:, c], r).min(initial=1e6)
                    < cost[r, c] + cfg.ambiguity_margin
                ):
                    ended.add(r)
                    continue
                d = int(cand[c])
                active[r].add(
                    pos, d, frame.boxes[d], float(frame.conf[d]), frame.embeddings[d], t
                )
                matched.add(d)
        if ended:
            finished.extend(tr for i, tr in enumerate(active) if i in ended)
            active = [tr for i, tr in enumerate(active) if i not in ended]
        for d in cand:
            if (di := int(d)) not in matched:
                tr = Tracklet()
                tr.add(
                    pos,
                    di,
                    frame.boxes[di],
                    float(frame.conf[di]),
                    frame.embeddings[di],
                    t,
                )
                active.append(tr)
    return finished + active


def _find_det(
    frame: FrameDetections, box: Sequence[float], min_iou: float
) -> int | None:
    if not len(frame.boxes):
        return None
    iou = box_iou_matrix(np.asarray([box], float), frame.boxes)[0]
    best = int(np.argmax(iou))
    return best if iou[best] >= min_iou else None


def _change_scores(tr: Tracklet, w: int) -> np.ndarray:
    n = len(tr.frames)
    scores = np.zeros(n)
    if n < 2 * w + 1:
        return scores
    log_h = np.log(np.maximum([b[3] - b[1] for b in tr.boxes], 1.0))
    embs = np.asarray(tr.embs)
    csum = np.vstack([np.zeros(embs.shape[1]), np.cumsum(embs, axis=0)])
    for i in range(w, n - w + 1):
        b, a = csum[i] - csum[i - w], csum[i + w] - csum[i]
        cos = float(b @ a / (np.linalg.norm(b) * np.linalg.norm(a) + 1e-12))
        scores[i] = (0.95 - cos) / 0.05 + abs(
            float(np.median(log_h[i - w : i]) - np.median(log_h[i : i + w]))
        ) / 0.15
    return scores


def _split_at_identity_changes(
    tracklets: list[Tracklet], cfg: AssocConfig
) -> list[Tracklet]:
    if cfg.change_threshold is None:
        return tracklets
    out: list[Tracklet] = []
    for tr in tracklets:
        scores = _change_scores(tr, cfg.change_window)
        cuts: list[int] = []
        for i in np.argsort(-scores):
            if scores[i] < cfg.change_threshold:
                break
            if all(abs(int(i) - c) >= cfg.change_window for c in cuts):
                cuts.append(int(i))
        rest = tr
        for i in sorted(cuts, reverse=True):
            rest, tail = rest.split(tr.frames[i])
            out.append(tail)
        out.append(rest)
    return [t for t in out if t.frames]


def _anchor_votes(
    frames: Sequence[FrameDetections],
    tracklets: list[Tracklet],
    anchors: Sequence[AnchorBoxes],
    cfg: AssocConfig,
) -> dict[int, list[tuple[int, str]]]:
    times = np.asarray([f.timestamp_s for f in frames])
    if not len(times):
        return {}
    owner = {
        (pos, det): k
        for k, tr in enumerate(tracklets)
        for pos, det in zip(tr.frames, tr.dets)
    }
    votes: dict[int, list[tuple[int, str]]] = {}
    for anc in anchors:
        pos = int(np.argmin(np.abs(times - anc.timestamp_s)))
        if abs(times[pos] - anc.timestamp_s) > 0.05:
            continue
        dp, dc = _find_det(frames[pos], anc.parent_box, cfg.anchor_iou), _find_det(
            frames[pos], anc.child_box, cfg.anchor_iou
        )
        if dp is not None and dc is not None and dp == dc:
            continue
        for role, det in (("parent", dp), ("child", dc)):
            if det is not None and (pos, det) in owner:
                votes.setdefault(owner[(pos, det)], []).append((pos, role))
    return votes


def _best_split(tr: Tracklet, lo_pos: int, hi_pos: int) -> int:
    idx = [i for i, p in enumerate(tr.frames) if lo_pos < p <= hi_pos]
    if not idx:
        return max(lo_pos + 1, min((lo_pos + hi_pos + 1) // 2, hi_pos))
    embs = np.asarray(tr.embs)
    best_i = min(
        idx,
        key=lambda i: float(
            (b := embs[max(0, i - 3) : i].mean(0))
            @ (a := embs[i : i + 3].mean(0))
            / (np.linalg.norm(b) * np.linalg.norm(a) + 1e-12)
        ),
    )
    return max(lo_pos + 1, min(tr.frames[best_i], hi_pos))


def _split_conflicting(
    tracklets: list[Tracklet],
    votes: dict[int, list[tuple[int, str]]],
    times: np.ndarray,
) -> tuple[list[Tracklet], dict[int, list[tuple[int, str]]], dict[int, str]]:
    out, out_votes, labels = [], {}, {}
    for k, tr in enumerate(tracklets):
        by_pos: dict[int, set[str]] = {}
        for pos, role in votes.get(k, []):
            by_pos.setdefault(pos, set()).add(role)
        clean = [
            (p, next(iter(rs))) for p, rs in sorted(by_pos.items()) if len(rs) == 1
        ]
        pieces, done = [(tr, clean)], []
        while pieces:
            piece, pv = pieces.pop()
            chg = next((i for i in range(1, len(pv)) if pv[i][1] != pv[i - 1][1]), None)
            if chg is None:
                done.append((piece, pv))
                continue
            at = _best_split(piece, pv[chg - 1][0], pv[chg][0])
            left, right = piece.split(at, times)
            pieces.extend(
                [
                    (left, [v for v in pv if v[0] < at]),
                    (right, [v for v in pv if v[0] >= at]),
                ]
            )
        for piece, pv in done:
            if piece.frames:
                if pv:
                    out_votes[len(out)], labels[len(out)] = pv, pv[0][1]
                out.append(piece)
    return out, out_votes, labels


def _localize_anchor_labels(
    tracklets: list[Tracklet],
    votes: dict[int, list[tuple[int, str]]],
    times: np.ndarray,
    window_s: float,
) -> tuple[list[Tracklet], dict[int, str]]:
    """Force anchor labels only on the merged union of ``±window_s`` intervals per tracklet."""
    out, labels = [], {}
    for k, tr in enumerate(tracklets):
        if k not in votes:
            out.append(tr)
            continue
        role = votes[k][0][1]
        merged: list[tuple[float, float]] = []
        for s, e in sorted(
            (times[p] - window_s, times[p] + window_s) for p, _ in votes[k]
        ):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        rest = tr
        for s, e in merged:
            before, rest = rest.split(
                int(np.searchsorted(times, s, side="left")), times
            )
            if before.frames:
                out.append(before)
            inside, rest = rest.split(
                int(np.searchsorted(times, e, side="right")), times
            )
            if inside.frames:
                labels[len(out)] = role
                out.append(inside)
        if rest.frames:
            out.append(rest)
    return out, labels


def _seed_without_anchors(tracklets: list[Tracklet]) -> dict[int, str]:
    order = sorted(range(len(tracklets)), key=lambda k: -tracklets[k].weight)
    if not order:
        return {}
    a = order[0]
    b = next(
        (k for k in order[1:] if set(tracklets[a].frames) & set(tracklets[k].frames)),
        None,
    )
    if b is None:
        return {a: "parent"}
    return (
        {a: "parent", b: "child"}
        if tracklets[a].median_height() >= tracklets[b].median_height()
        else {a: "child", b: "parent"}
    )


def _is_static_false_positive(
    tr: Tracklet, times: np.ndarray, cfg: AssocConfig
) -> bool:
    if (
        times[tr.frames[-1]] - times[tr.frames[0]] < cfg.static_min_s
        or tr.mean_conf() >= cfg.static_max_conf
    ):
        return False
    boxes = np.asarray(tr.boxes)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    return (
        float(np.max(np.std(centers, axis=0)))
        / max(float(np.median(boxes[:, 3] - boxes[:, 1])), 1.0)
        < cfg.static_max_motion
    )


def _fit_size_model(
    tracklets: list[Tracklet], assigned: dict[int, str]
) -> SizeModel | None:
    rows = [
        (float(b[3]), float(np.log(b[3] - b[1])), r == "parent")
        for k, r in assigned.items()
        for b in tracklets[k].boxes
        if b[3] - b[1] > 1
    ]
    if not rows:
        return None
    xs, ys, is_p = (
        np.asarray([r[0] for r in rows]),
        np.asarray([r[1] for r in rows]),
        np.asarray([r[2] for r in rows], bool),
    )
    if is_p.sum() < 20 or (~is_p).sum() < 20:
        return None
    design = np.column_stack([xs, is_p, ~is_p]).astype(float)
    coef, *_ = np.linalg.lstsq(design, ys, rcond=None)
    slope, a_p, a_c = float(coef[0]), float(coef[1]), float(coef[2])
    if slope < 0.0:
        slope = 0.0
        a_p = float(np.mean(ys[is_p]))
        a_c = float(np.mean(ys[~is_p]))
        resid = ys - np.where(is_p, a_p, a_c)
    else:
        resid = ys - design @ coef
    return (slope, a_p, a_c, max(float(np.std(resid)), 0.1))


def _size_llr(tr: Tracklet, model: SizeModel, cap: float = 3.0) -> np.ndarray:
    slope, a_p, a_c, sigma = model
    boxes = np.asarray(tr.boxes)
    base = np.log(np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)) - slope * boxes[:, 3]
    return np.clip(
        -0.5 * ((base - a_p) / sigma) ** 2 + 0.5 * ((base - a_c) / sigma) ** 2,
        -cap,
        cap,
    )


def _role_prototypes(
    tracklets: list[Tracklet], assigned: dict[int, str], proto_k: int = 1
) -> dict[str, np.ndarray]:
    protos: dict[str, np.ndarray] = {}
    for role in ROLES:
        members = [k for k, r in assigned.items() if r == role]
        if not members:
            continue
        embs = np.asarray([tracklets[k].mean_emb() for k in members])
        w = np.asarray([tracklets[k].weight for k in members])
        if proto_k <= 1 or len(members) == 1:
            e = np.average(embs, axis=0, weights=w)
            protos[role] = (e / (np.linalg.norm(e) + 1e-12))[None, :]
        else:
            chosen = [int(np.argmax(w))]
            while len(chosen) < min(proto_k, len(members)):
                sims = (embs @ embs[chosen].T).max(axis=1)
                sims[chosen] = np.inf
                chosen.append(int(np.argmin(sims)))
            protos[role] = embs[chosen]
    return protos


def _prototype_similarity(emb: np.ndarray, bank: np.ndarray, top_k: int) -> float:
    sims = bank @ emb
    return (
        float(sims[0])
        if len(sims) <= 1
        else float(np.mean(np.sort(sims)[-min(max(1, top_k), len(sims)) :]))
    )


class _MaxFenwick:
    def __init__(self, n: int) -> None:
        self.n, self.val, self.arg = (
            n,
            np.full(n + 1, -np.inf),
            np.full(n + 1, -1, dtype=int),
        )

    def update(self, i: int, value: float, payload: int) -> None:
        i += 1
        while i <= self.n:
            if value > self.val[i]:
                self.val[i], self.arg[i] = value, payload
            i += i & -i

    def query(self, i: int) -> tuple[float, int]:
        best, arg, i = -np.inf, -1, i + 1
        while i > 0:
            if self.val[i] > best:
                best, arg = self.val[i], int(self.arg[i])
            i -= i & -i
        return best, arg


def _best_chain(
    tracklets: list[Tracklet],
    node_weight: np.ndarray,
    times: np.ndarray,
    cfg: AssocConfig,
) -> list[int]:
    n = len(tracklets)
    if n == 0:
        return []
    starts, ends = np.asarray([t.frames[0] for t in tracklets]), np.asarray(
        [t.frames[-1] for t in tracklets]
    )
    near_s = max(cfg.continuity_gap_s, cfg.jump_window_s)
    tree, dp, prev = (
        _MaxFenwick(len(times)),
        np.full(n, -np.inf),
        np.full(n, -1, dtype=int),
    )
    by_end: list[list[int]] = [[] for _ in range(len(times))]
    for j in np.argsort(starts, kind="stable"):
        if not np.isfinite(node_weight[j]):
            continue
        sj, t_start = int(starts[j]), times[int(starts[j])]
        far_cut = min(
            int(np.searchsorted(times, t_start - near_s, side="left")) - 1, sj - 1
        )
        best, arg = tree.query(far_cut) if far_cut >= 0 else (-np.inf, -1)
        if best < 0:
            best, arg = 0.0, -1
        fb = np.asarray(tracklets[j].boxes[0])
        for pos in range(max(far_cut + 1, 0), sj):
            for i in by_end[pos]:
                gap, lb = t_start - times[ends[i]], np.asarray(tracklets[i].boxes[-1])
                trans = 0.0
                if (
                    gap <= cfg.continuity_gap_s
                    and box_iou_matrix(lb[None], fb[None])[0, 0] > 0.1
                ):
                    trans = cfg.continuity_bonus
                elif gap <= cfg.jump_window_s:
                    h = max(lb[3] - lb[1], fb[3] - fb[1], 1.0)
                    if (
                        np.linalg.norm(((lb[:2] + lb[2:]) - (fb[:2] + fb[2:])) / 2)
                        > cfg.jump_max * h
                    ):
                        trans = -cfg.jump_penalty
                if dp[i] + trans > best:
                    best, arg = dp[i] + trans, i
        dp[j], prev[j] = node_weight[j] + best, arg
        by_end[int(ends[j])].append(int(j))
        tree.update(int(ends[j]), dp[j], int(j))
    j = int(np.argmax(dp))
    if not np.isfinite(dp[j]) or dp[j] <= 0:
        return []
    chain = []
    while j >= 0:
        chain.append(j)
        j = int(prev[j])
    return chain[::-1]


def score_tracklets_clutter(
    tracklets: Sequence[Tracklet],
    frames: Sequence[FrameDetections],
    frames_dir: Path,
    clutter_backend: Any,
    samples_per_tracklet: int = 3,
) -> np.ndarray:
    """Score each tracklet's probability of being a real person via SigLIP 2 zero-shot prompts."""
    import cv2

    from video_inference.frames import read_frame_image_map

    if not tracklets:
        return np.zeros(0, np.float32)
    img_map, crops, counts, cache = read_frame_image_map(frames_dir), [], [], {}
    for tr in tracklets:
        idxs = np.linspace(
            0, len(tr.frames) - 1, min(samples_per_tracklet, len(tr.frames)), dtype=int
        )
        cnt = 0
        for idx in idxs:
            fi = frames[tr.frames[int(idx)]].frame_idx
            if fi not in cache:
                raw = cv2.imread(str(img_map[fi]))
                cache[fi] = (
                    cv2.cvtColor(raw, cv2.COLOR_BGR2RGB) if raw is not None else None
                )
            if (img := cache[fi]) is None:
                continue
            h, w = img.shape[:2]
            x1, y1, x2, y2 = np.round(tr.boxes[int(idx)]).astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                crops.append(img[y1:y2, x1:x2])
                cnt += 1
        counts.append(cnt)
    scores = clutter_backend.score_clutter(crops) if crops else np.zeros(0, np.float32)
    out, off = np.ones(len(tracklets), np.float32), 0
    for k, cnt in enumerate(counts):
        if cnt > 0:
            out[k] = float(np.median(scores[off : off + cnt]))
            off += cnt
    return out


def _fill_gaps(
    frames: Sequence[FrameDetections],
    kept: Sequence[np.ndarray],
    occupied: dict[str, dict[int, tuple[int, int]]],
    tracklets: list[Tracklet],
    used: dict[int, set[int]],
    cfg: AssocConfig,
) -> list[tuple]:
    rows: list[tuple] = []
    for role in ROLES:
        positions = sorted(occupied[role])
        for p0, p1 in zip(positions, positions[1:]):
            t0, t1 = frames[p0].timestamp_s, frames[p1].timestamp_s
            if p1 - p0 < 2 or t1 - t0 > cfg.fill_max_gap_s:
                continue
            k0, i0 = occupied[role][p0]
            k1, i1 = occupied[role][p1]
            b0, b1 = np.asarray(tracklets[k0].boxes[i0]), np.asarray(
                tracklets[k1].boxes[i1]
            )
            for pos in range(p0 + 1, p1):
                fr = frames[pos]
                cand = [d for d in kept[pos] if d not in used.setdefault(pos, set())]
                if not cand:
                    continue
                alpha = (fr.timestamp_s - t0) / max(t1 - t0, 1e-9)
                iou = box_iou_matrix(
                    ((1 - alpha) * b0 + alpha * b1)[None], fr.boxes[cand]
                )[0]
                if iou[(j := int(np.argmax(iou)))] < cfg.fill_iou:
                    continue
                det = int(cand[j])
                used[pos].add(det)
                b = [float(v) for v in fr.boxes[det]]
                rows.append(
                    (
                        fr.frame_idx,
                        fr.timestamp_s,
                        role,
                        *b,
                        float(fr.conf[det]),
                        det,
                        True,
                    )
                )
    return rows


def associate_two_people(
    frames: Sequence[FrameDetections],
    anchors: Sequence[AnchorBoxes],
    cfg: AssocConfig | None = None,
    *,
    clutter_backend: Any = None,
    frames_dir: Path | None = None,
) -> pd.DataFrame:
    """Assign parent/child identities to detections across a whole recording."""
    cfg = cfg or AssocConfig()
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    times = np.asarray([f.timestamp_s for f in frames])
    kept = [dedup_frame(f, cfg) for f in frames]
    strong = [k[f.conf[k] >= cfg.track_conf] for f, k in zip(frames, kept)]
    faint = [k[f.conf[k] < cfg.track_conf] for f, k in zip(frames, kept)]
    tracklets = build_tracklets(frames, cfg, strong) + [
        tr
        for tr in build_tracklets(frames, cfg, faint)
        if times[tr.frames[-1]] - times[tr.frames[0]] >= cfg.min_faint_s
    ]
    if not tracklets:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    tracklets = _split_at_identity_changes(tracklets, cfg)
    tracklets, votes, forced = _split_conflicting(
        tracklets, _anchor_votes(frames, tracklets, anchors, cfg), times
    )
    if cfg.anchor_force_s is not None and forced:
        tracklets, forced = _localize_anchor_labels(
            tracklets, votes, times, cfg.anchor_force_s
        )
    if not tracklets:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    labels = dict(forced) if forced else _seed_without_anchors(tracklets)
    static = np.asarray(
        [_is_static_false_positive(tr, times, cfg) for tr in tracklets], dtype=bool
    )
    if clutter_backend is not None and frames_dir is not None:
        static |= (
            score_tracklets_clutter(tracklets, frames, frames_dir, clutter_backend)
            < cfg.clutter_min_person_prob
        )
    coverage = np.asarray(
        [
            float(np.sum(np.clip((np.asarray(tr.confs) - 0.1) / 0.2, -0.5, 1.0)))
            for tr in tracklets
        ]
    )
    chains = {r: [k for k, v in forced.items() if v == r] for r in ROLES}
    evidence = np.zeros(len(tracklets))

    for _ in range(cfg.chain_rounds):
        protos = _role_prototypes(tracklets, labels, proto_k=cfg.proto_k)
        size_model = _fit_size_model(tracklets, labels)
        evidence = np.zeros(len(tracklets))
        for k, tr in enumerate(tracklets):
            pd_ev = np.zeros(len(tr.frames))
            if len(protos) == 2:
                emb = tr.mean_emb()
                pd_ev += cfg.app_scale * (
                    _prototype_similarity(emb, protos["parent"], cfg.proto_top_k)
                    - _prototype_similarity(emb, protos["child"], cfg.proto_top_k)
                )
            if size_model is not None:
                pd_ev += cfg.size_weight * _size_llr(tr, size_model)
            evidence[k] = cfg.evidence_weight * float(np.sum(np.clip(pd_ev, -3, 3)))
        for role in ROLES:
            other, sign = ("child", 1.0) if role == "parent" else ("parent", -1.0)
            other_frames = {pos for k in chains[other] for pos in tracklets[k].frames}
            overlap = np.asarray(
                [
                    sum(p in other_frames for p in tr.frames) / len(tr.frames)
                    for tr in tracklets
                ]
            )
            weight = coverage + sign * evidence * (1.0 - cfg.cooccur_discount * overlap)
            weight[static] = -np.inf
            weight[chains[other]] = -np.inf
            for k, r in forced.items():
                weight[k] = 1e6 if r == role else -np.inf
            chains[role] = _best_chain(tracklets, weight, times, cfg)
        labels = {k: r for r in ROLES for k in chains[r]}

    occupied: dict[str, dict[int, tuple[int, int]]] = {r: {} for r in ROLES}
    for role in ROLES:
        for k in chains[role]:
            for i, pos in enumerate(tracklets[k].frames):
                occupied[role].setdefault(pos, (k, i))

    in_chain = {k for r in ROLES for k in chains[r]}
    for k in sorted(
        (
            k
            for k, t in enumerate(tracklets)
            if k not in in_chain and not static[k] and t.mean_conf() >= cfg.rescue_conf
        ),
        key=lambda k: -tracklets[k].weight,
    ):
        tr = tracklets[k]
        opts = [
            r
            for r in ROLES
            if sum(p not in occupied[r] for p in tr.frames) / len(tr.frames)
            >= 1 - cfg.max_overlap_frac
        ]
        if not opts:
            continue
        role = (
            ("parent" if evidence[k] >= 0 else "child") if len(opts) == 2 else opts[0]
        )
        for i, pos in enumerate(tr.frames):
            occupied[role].setdefault(pos, (k, i))

    rows: list[tuple] = []
    used: dict[int, set[int]] = {}
    for role in ROLES:
        for pos, (k, i) in occupied[role].items():
            tr = tracklets[k]
            det = tr.dets[i]
            if det in used.setdefault(pos, set()):
                continue
            used[pos].add(det)
            b, fr = [float(v) for v in tr.boxes[i]], frames[pos]
            rows.append(
                (
                    fr.frame_idx,
                    fr.timestamp_s,
                    role,
                    *b,
                    float(tr.confs[i]),
                    int(det),
                    False,
                )
            )
    rows.extend(_fill_gaps(frames, kept, occupied, tracklets, used, cfg))
    return (
        pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        .sort_values(["frame_idx", "role"])
        .reset_index(drop=True)
    )


def anchors_from_portal_labels(
    labels: Sequence[dict], tracks: pd.DataFrame
) -> list[AnchorBoxes]:
    """Convert portal ``anchors.json`` entries into :class:`AnchorBoxes`."""
    by_key = {
        (int(r.frame_idx), int(r.track_id)): r for r in tracks.itertuples(index=False)
    }
    anchors: list[AnchorBoxes] = []
    for entry in labels:
        if entry.get("skipped"):
            continue
        fv, pid, cid = (
            entry.get("frame_idx"),
            entry.get("parent_track_id"),
            entry.get("child_track_id"),
        )
        if fv is None or pid is None or cid is None:
            continue
        p, c = by_key.get((int(fv), int(pid))), by_key.get((int(fv), int(cid)))
        if p is not None and c is not None:
            anchors.append(
                AnchorBoxes(
                    float(p.timestamp_s),
                    (p.bbox_x1, p.bbox_y1, p.bbox_x2, p.bbox_y2),
                    (c.bbox_x1, c.bbox_y1, c.bbox_x2, c.bbox_y2),
                )
            )
    return anchors


def assignment_to_tables(
    assign: pd.DataFrame, frames: Sequence[FrameDetections]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vectorized conversion of association rows into ``tracks_2d`` and ``pose_3d`` tables."""
    if assign.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS), pd.DataFrame(columns=POSE_COLUMNS)
    tids = assign["role"].map(ROLE_TRACK_ID).to_numpy(int)
    fidxs, ts, roles, didxs = (
        assign["frame_idx"].to_numpy(int),
        assign["timestamp_s"].to_numpy(float),
        assign["role"].to_numpy(str),
        assign["det_index"].to_numpy(int),
    )
    order = np.lexsort((tids, fidxs))
    fidxs, ts, tids, roles, didxs = (
        fidxs[order],
        ts[order],
        tids[order],
        roles[order],
        didxs[order],
    )
    tracks = pd.DataFrame(
        {
            "frame_idx": fidxs,
            "timestamp_s": ts,
            "track_id": tids,
            "track_label": roles,
            "bbox_x1": assign["x1"].to_numpy(float)[order],
            "bbox_y1": assign["y1"].to_numpy(float)[order],
            "bbox_x2": assign["x2"].to_numpy(float)[order],
            "bbox_y2": assign["y2"].to_numpy(float)[order],
            "track_confidence": assign["conf"].to_numpy(float)[order],
        },
        columns=TRACK_COLUMNS,
    )
    by_frame = {f.frame_idx: f for f in frames}
    kps = np.stack(
        [by_frame[int(f)].keypoints[int(d)] for f, d in zip(fidxs, didxs)], axis=0
    )
    nr, nk = kps.shape[:2]
    pose = pd.DataFrame(
        {
            "frame_idx": np.repeat(fidxs, nk),
            "timestamp_s": np.repeat(ts, nk),
            "track_id": np.repeat(tids, nk),
            "track_label": np.repeat(roles, nk),
            "keypoint_name": np.tile(np.array([f"kp_{k:03d}" for k in range(nk)]), nr),
            "x_m": kps[:, :, 0].reshape(-1),
            "y_m": kps[:, :, 1].reshape(-1),
            "z_m": np.zeros(nr * nk),
            "keypoint_confidence": kps[:, :, 2].reshape(-1),
        },
        columns=POSE_COLUMNS,
    )
    return tracks, pose


def summarize_assignment(assign: pd.DataFrame, n_frames: int, n_anchors: int) -> dict:
    """Plain-language coverage summary for logs and the results zip."""
    if len(assign):
        both = int((assign.groupby("frame_idx")["role"].nunique() >= 2).sum())
        per_role, filled = assign["role"].value_counts().to_dict(), int(
            assign["filled"].sum()
        )
    else:
        per_role, both, filled = {}, 0, 0
    return {
        "frames": int(n_frames),
        "anchors_used": int(n_anchors),
        "frames_with_parent": int(per_role.get("parent", 0)),
        "frames_with_child": int(per_role.get("child", 0)),
        "frames_with_both": both,
        "share_with_both": both / n_frames if n_frames else 0.0,
        "gap_filled_rows": filled,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Assign parent/child identities from a camera's detection cache."""
    from video_inference.detection_cache import DetCache

    p = argparse.ArgumentParser(
        description="Label parent and child across a recording."
    )
    p.add_argument("--camera-dir", type=Path, required=True)
    p.add_argument("--cache", default="intermediate/detections.npz")
    p.add_argument("--anchors-json", type=Path, default=None)
    p.add_argument("--anchor-tracks", default="tracks_2d.csv")
    p.add_argument("--tracks-output", default="tracks_2d_filtered.csv")
    p.add_argument("--pose-output", default="pose_3d_filtered.csv")
    p.add_argument("--summary-output", default="two_person_summary.json")
    p.add_argument("--proto-k", type=int, default=1)
    args = p.parse_args(argv)

    cache_path = args.camera_dir / args.cache
    if not cache_path.exists():
        raise SystemExit(
            f"No detection cache at {cache_path}. Run with --tracker-backend offline first."
        )
    cache = DetCache.load(cache_path)
    frames = cache.to_frames()
    anchors = (
        anchors_from_portal_labels(
            json.loads(args.anchors_json.read_text("utf-8")),
            pd.read_csv(args.camera_dir / args.anchor_tracks),
        )
        if args.anchors_json is not None and args.anchors_json.exists()
        else []
    )
    assign = associate_two_people(frames, anchors, AssocConfig(proto_k=args.proto_k))
    tracks_df, pose_df = assignment_to_tables(assign, frames)
    tracks_df.to_csv(args.camera_dir / args.tracks_output, index=False)
    pose_df.to_csv(args.camera_dir / args.pose_output, index=False)
    summary = summarize_assignment(assign, cache.n_frames, len(anchors))
    (args.camera_dir / args.summary_output).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[two-person] {args.camera_dir.name}: both in {summary['share_with_both']:.0%} of {summary['frames']} frames ({summary['anchors_used']} anchors)."
    )


if __name__ == "__main__":
    main()

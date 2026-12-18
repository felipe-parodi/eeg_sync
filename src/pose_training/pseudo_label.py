"""Teacher pseudo-labeling with yolo11x-pose (with optional horizontal-flip TTA)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import (
    add_dataclass_args,
    build_person_record,
    config_from_args,
    load_manifest,
    load_yolo,
    make_frame_record,
    read_bgr_safe,
    summarize_labels,
    to_numpy,
    write_label_payload,
)
from .boxes import box_iou, clean_detection_boxes, dedup_persons_oks
from .coco import FLIP_IDX

DEFAULT_MANIFEST = TRAINING_DATA_DIR / "frame_manifest.csv"
DEFAULT_OUTPUT = TRAINING_DATA_DIR / "pseudo_labels_raw.json"
DEFAULT_TEACHER = "yolo11x-pose.pt"
_ALIASES = {"manifest_path": "manifest", "output_path": "output"}
_to_numpy = to_numpy


@dataclass
class PseudoLabelConfig:
    """Configuration for the teacher pseudo-labeling stage."""

    manifest_path: Path = DEFAULT_MANIFEST
    output_path: Path = DEFAULT_OUTPUT
    teacher_weights: str = DEFAULT_TEACHER
    device: str = "0"
    imgsz: int = 960
    conf: float = 0.25
    iou: float = 0.7
    tta: bool = True
    tta_match_iou: float = 0.5
    max_persons: int = 6
    batch_size: int = 16


def extract_persons(
    boxes_xyxy: np.ndarray,
    boxes_conf: np.ndarray,
    kpts_xy: np.ndarray,
    kpts_conf: np.ndarray,
    max_persons: int,
) -> List[Dict[str, Any]]:
    """Build up to ``max_persons`` person records from one frame's detections."""
    if boxes_xyxy.shape[0] == 0:
        return []
    order = clean_detection_boxes(boxes_xyxy, boxes_conf)
    ps = [
        build_person_record(
            boxes_xyxy[i], float(boxes_conf[i]), kpts_xy[i], kpts_conf[i]
        )
        for i in order
    ]
    return dedup_persons_oks(ps)[:max_persons]


def flip_persons_back(
    persons: List[Dict[str, Any]], width: int
) -> List[Dict[str, Any]]:
    """Map persons detected on a horizontally-flipped image back to original coords."""
    w = float(width)
    out: List[Dict[str, Any]] = []
    for p in persons:
        x1, y1, x2, y2 = p["bbox_xyxy"]
        nx1, nx2 = max(0.0, min(w, width - 1 - x2)), max(0.0, min(w, width - 1 - x1))
        kpts = p["keypoints"]
        out.append(
            {
                "bbox_xyxy": [nx1, float(y1), nx2, float(y2)],
                "box_conf": float(p["box_conf"]),
                "keypoints": [
                    [width - 1 - x, y, c] for x, y, c in (kpts[s] for s in FLIP_IDX)
                ],
            }
        )
    return out


def _average_persons(
    a: Dict[str, Any], b: Dict[str, Any], max_dist_frac: float = 0.25
) -> Dict[str, Any]:
    box = [(a["bbox_xyxy"][i] + b["bbox_xyxy"][i]) / 2.0 for i in range(4)]
    max_d = max_dist_frac * (hypot(box[2] - box[0], box[3] - box[1]) + 1e-6)
    kpts = []
    for (ax, ay, ac), (bx, by, bc) in zip(a["keypoints"], b["keypoints"]):
        tot = ac + bc
        if tot <= 0.0:
            kpts.append([(ax + bx) / 2.0, (ay + by) / 2.0, 0.0])
        elif ac > 0.0 and bc > 0.0 and hypot(ax - bx, ay - by) > max_d:
            bx_, by_, bc_ = (ax, ay, ac) if ac >= bc else (bx, by, bc)
            kpts.append([bx_, by_, bc_ * 0.5])
        else:
            kpts.append(
                [(ax * ac + bx * bc) / tot, (ay * ac + by * bc) / tot, tot / 2.0]
            )
    return {
        "bbox_xyxy": box,
        "box_conf": (a["box_conf"] + b["box_conf"]) / 2.0,
        "keypoints": kpts,
    }


def merge_persons(
    persons_a: List[Dict[str, Any]],
    persons_b: List[Dict[str, Any]],
    max_persons: int,
    match_iou: float = 0.5,
) -> List[Dict[str, Any]]:
    """Greedily match two prediction sets by best IoU and average matches."""
    used_b: set[int] = set()
    merged: List[Dict[str, Any]] = []
    for pa in persons_a:
        best_i, best_iou = -1, match_iou
        for i, pb in enumerate(persons_b):
            if (
                i not in used_b
                and (iou := box_iou(pa["bbox_xyxy"], pb["bbox_xyxy"])) >= best_iou
            ):
                best_i, best_iou = i, iou
        if best_i >= 0:
            used_b.add(best_i)
            merged.append(_average_persons(pa, persons_b[best_i]))
        else:
            merged.append(pa)
    merged.extend(pb for i, pb in enumerate(persons_b) if i not in used_b)
    merged.sort(key=lambda p: p["box_conf"], reverse=True)
    return merged[:max_persons]


def _result_to_arrays(result: Any):
    """Pull boxes/keypoints arrays out of an Ultralytics result-like object."""
    boxes, kpts = getattr(result, "boxes", None), getattr(result, "keypoints", None)
    if boxes is None or kpts is None:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0, 17, 2)), np.zeros((0, 17))
    kxy = to_numpy(kpts.xy)
    kconf = (
        to_numpy(kpts.conf)
        if getattr(kpts, "conf", None) is not None
        else np.ones(kxy.shape[:2])
    )
    return to_numpy(boxes.xyxy), to_numpy(boxes.conf), kxy, kconf


def run_pseudo_labeling(
    config: PseudoLabelConfig, model: Optional[Any] = None
) -> Dict[str, Any]:
    """Run the teacher over every frame in the manifest and write JSON."""
    rows = load_manifest(config.manifest_path)
    model = load_yolo(config.teacher_weights, model)
    kw = dict(
        imgsz=config.imgsz,
        conf=config.conf,
        iou=config.iou,
        device=config.device,
        verbose=False,
    )
    records: List[Dict[str, Any]] = []
    bs = max(1, config.batch_size)
    for start in range(0, len(rows), bs):
        chunk = rows[start : start + bs]
        paths = [r["frame_path"] for r in chunk]
        imgs = [read_bgr_safe(p) for p in paths]
        results = model(
            [im if im is not None else p for im, p in zip(imgs, paths)], **kw
        )
        fmap: Dict[int, Any] = {}
        if config.tta:
            valid = [i for i, im in enumerate(imgs) if im is not None]
            if valid:
                fmap = dict(
                    zip(valid, model([cv2.flip(imgs[i], 1) for i in valid], **kw))
                )
        for idx, (row, res) in enumerate(zip(chunk, results)):
            h, w = getattr(res, "orig_shape", (None, None))
            ps = extract_persons(*_result_to_arrays(res), config.max_persons)
            if idx in fmap and w is not None:
                fp = flip_persons_back(
                    extract_persons(*_result_to_arrays(fmap[idx]), config.max_persons),
                    w,
                )
                ps = merge_persons(ps, fp, config.max_persons, config.tta_match_iou)
            records.append(make_frame_record(row, w, h, ps))
    return write_label_payload(config, config.teacher_weights, records)


def summarize_pseudo_labels(payload: Dict[str, Any]) -> str:
    """Return a short summary: frame and instance counts, empty frames."""
    return summarize_labels(payload, include_two_person=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pseudo-label sampled frames with yolo11x-pose."
    )
    add_dataclass_args(
        p, PseudoLabelConfig(), skip=("tta_match_iou",), aliases=_ALIASES
    )
    return p


def main() -> None:
    cfg = config_from_args(
        PseudoLabelConfig,
        build_arg_parser().parse_args(),
        skip=("tta_match_iou",),
        aliases=_ALIASES,
    )
    payload = run_pseudo_labeling(cfg)
    print(f"Wrote pseudo-labels: {cfg.output_path}\n{summarize_pseudo_labels(payload)}")


if __name__ == "__main__":
    main()

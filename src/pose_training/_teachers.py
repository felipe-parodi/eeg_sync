"""Shared teacher I/O, top-down batching, YOLO loader, and dataclass CLI helpers."""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import cv2
import numpy as np

from video_inference.weights import resolve_weights

from .boxes import clean_detection_boxes, dedup_persons_oks

T = TypeVar("T")


def norm_frame_path(path: str) -> str:
    """Normalize a frame path for cross-OS / relative-vs-absolute matching."""
    return os.path.normcase(str(Path(path).resolve()))


def to_numpy(value: Any) -> np.ndarray:
    """Convert a torch tensor or array-like to a CPU numpy array."""
    return value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)


def load_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    """Load a frame_manifest.csv into row dicts."""
    with Path(manifest_path).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_bgr_safe(path: str) -> Optional[np.ndarray]:
    """Read an image via OpenCV, returning None on missing/unreadable files."""
    try:
        return cv2.imread(str(path))
    except Exception:
        return None


def load_yolo(weights: str, model: Optional[Any] = None) -> Any:
    """Return ``model`` if supplied, else load a YOLO checkpoint via resolve_weights."""
    if model is not None:
        return model
    from ultralytics import YOLO

    return YOLO(resolve_weights(weights))


def resolve_torch_device(device: str) -> str:
    """Resolve torch device with safe fallback on single-GPU/CPU hosts."""
    import torch

    dev = str(device)
    if dev.startswith("cuda"):
        if not torch.cuda.is_available():
            return "cpu"
        parts = dev.split(":")
        if len(parts) == 2 and parts[1].isdigit():
            if int(parts[1]) >= torch.cuda.device_count():
                return "cuda:0"
    return dev


def build_person_record(
    bbox_xyxy: np.ndarray,
    box_conf: float,
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
) -> Dict[str, Any]:
    """Assemble one person record in the shared pseudo-label schema."""
    kxy = np.asarray(keypoints_xy, dtype=float).reshape(-1, 2)
    ksc = np.asarray(keypoint_scores, dtype=float).reshape(-1)
    box = [float(v) for v in np.asarray(bbox_xyxy, dtype=float).reshape(-1)]
    kpts = [[float(x), float(y), float(s)] for (x, y), s in zip(kxy, ksc)]
    return {"bbox_xyxy": box, "box_conf": float(box_conf), "keypoints": kpts}


def make_frame_record(
    row: Dict[str, str],
    width: Optional[int],
    height: Optional[int],
    persons: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build one frame record in the shared pseudo-label schema."""
    return {
        "frame_path": row["frame_path"],
        "participant": row["participant"],
        "angle": row["angle"],
        "split": row["split"],
        "source_video": row.get("source_video", ""),
        "source_timestamp_s": float(row.get("source_timestamp_s", 0.0)),
        "width": int(width) if width is not None else None,
        "height": int(height) if height is not None else None,
        "persons": persons,
    }


def write_label_payload(
    config: Any, teacher: str, frame_records: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Serialize and write a teacher pseudo-label payload JSON."""
    cfg_d = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}
    payload = {"config": cfg_d, "teacher": teacher, "frames": frame_records}
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    config.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def summarize_labels(payload: Dict[str, Any], include_two_person: bool = False) -> str:
    """Short summary of frames, instances, and empty frames."""
    frames = payload["frames"]
    inst = sum(len(f["persons"]) for f in frames)
    empty = sum(not f["persons"] for f in frames)
    if include_two_person:
        two = sum(len(f["persons"]) >= 2 for f in frames)
        return (
            f"Frames: {len(frames)}; instances: {inst}; "
            f"empty frames: {empty}; frames with >=2 persons: {two}"
        )
    return f"Frames: {len(frames)}; instances: {inst}; empty: {empty}"


def top_person_boxes(
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    class_ids: np.ndarray,
    person_class_id: int,
    max_persons: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep the top ``max_persons`` person boxes by confidence (IoU-NMS only)."""
    boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    confs = np.asarray(confs, dtype=float).reshape(-1)
    idx = np.where(np.asarray(class_ids).reshape(-1) == person_class_id)[0]
    if idx.size == 0:
        return np.zeros((0, 4)), np.zeros((0,))
    pb, pc = boxes[idx], confs[idx]
    kept = clean_detection_boxes(pb, pc)[:max_persons]
    return pb[kept], pc[kept]


def extract_det_person_boxes(
    det: Any, person_class_id: int, max_persons: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract top person boxes from an Ultralytics detection result."""
    if det.boxes is None or len(det.boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,))
    cls_attr = getattr(det.boxes, "cls", None)
    cls = (
        to_numpy(cls_attr).astype(int)
        if cls_attr is not None
        else np.zeros(len(det.boxes), int)
    )
    return top_person_boxes(
        to_numpy(det.boxes.xyxy),
        to_numpy(det.boxes.conf),
        cls,
        person_class_id,
        max_persons,
    )


def load_cached_boxes(
    boxes_json: Optional[Path], max_persons: int
) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Load precomputed person boxes from a prior teacher JSON, keyed by resolved path."""
    if boxes_json is None:
        return None
    payload = json.loads(Path(boxes_json).read_text(encoding="utf-8"))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for frame in payload.get("frames", []):
        ps = frame.get("persons", [])[:max_persons]
        bx = np.array([p["bbox_xyxy"] for p in ps], float) if ps else np.zeros((0, 4))
        cf = np.array([p["box_conf"] for p in ps], float) if ps else np.zeros((0,))
        out[norm_frame_path(frame["frame_path"])] = (bx, cf)
    return out


def run_topdown_teacher(
    config: Any,
    teacher: str,
    infer_batch: Callable[
        [List[np.ndarray], List[Tuple[np.ndarray, np.ndarray]]],
        List[List[Dict[str, Any]]],
    ],
    detector: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run batched detection (or cached boxes) + top-down pose over a manifest."""
    rows = load_manifest(config.manifest_path)
    cached = load_cached_boxes(getattr(config, "boxes_json", None), config.max_persons)
    if cached is None:
        detector = load_yolo(config.detector_weights, detector)
    records: List[Dict[str, Any]] = []
    bs = max(1, getattr(config, "batch_size", 16))
    empty = (np.zeros((0, 4)), np.zeros((0,)))
    for start in range(0, len(rows), bs):
        chunk = rows[start : start + bs]
        imgs = [read_bgr_safe(r["frame_path"]) for r in chunk]
        valid = [i for i, im in enumerate(imgs) if im is not None]
        v_imgs = [imgs[i] for i in valid]
        if cached is not None:
            v_bx = [
                cached.get(norm_frame_path(chunk[i]["frame_path"]), empty)
                for i in valid
            ]
        elif valid:
            dets = detector(
                v_imgs,
                imgsz=config.det_imgsz,
                conf=config.det_conf,
                device=config.det_device,
                classes=[config.person_class_id],
                verbose=False,
            )
            v_bx = [
                extract_det_person_boxes(d, config.person_class_id, config.max_persons)
                for d in dets
            ]
        else:
            v_bx = []
        by_i = dict(zip(valid, infer_batch(v_imgs, v_bx) if valid else []))
        for i, row in enumerate(chunk):
            im = imgs[i]
            if im is None:
                records.append(make_frame_record(row, None, None, []))
            else:
                h, w = im.shape[:2]
                ps = dedup_persons_oks(by_i.get(i, []))
                records.append(make_frame_record(row, w, h, ps))
    return write_label_payload(config, teacher, records)


def add_dataclass_args(
    parser: argparse.ArgumentParser,
    defaults: Any,
    *,
    skip: Sequence[str] = (),
    aliases: Optional[Dict[str, str]] = None,
) -> None:
    """Add CLI flags automatically from a dataclass instance's fields."""
    amap = aliases or {}
    for f in fields(defaults):
        if f.name in skip:
            continue
        flag = "--" + amap.get(f.name, f.name).replace("_", "-")
        val = getattr(defaults, f.name)
        if isinstance(val, bool):
            parser.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=val
            )
        elif isinstance(val, Path):
            parser.add_argument(flag, default=str(val), type=str)
        elif val is None:
            parser.add_argument(flag, default=None, type=str)
        else:
            parser.add_argument(flag, default=val, type=type(val))


def config_from_args(
    cls: type[T],
    args: argparse.Namespace,
    *,
    skip: Sequence[str] = (),
    aliases: Optional[Dict[str, str]] = None,
    path_fields: Sequence[str] = (),
) -> T:
    """Construct dataclass ``cls`` from parsed argparse Namespace."""
    amap, defaults, kw = aliases or {}, cls(), {}
    for f in fields(cls):
        if f.name in skip:
            continue
        val = getattr(args, amap.get(f.name, f.name))
        is_path = isinstance(getattr(defaults, f.name), Path) or f.name in path_fields
        kw[f.name] = (Path(val) if val is not None else None) if is_path else val
    return cls(**kw)

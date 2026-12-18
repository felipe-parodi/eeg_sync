"""Ultralytics 2D pose inference runner with configurable multi-person tracking."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .device import add_dataclass_cli_args, dataclass_from_args, resolve_device
from .frames import iter_image_paths, read_frame_index
from .trackers import TrackerAdapter, make_tracker
from .tracking import (
    AssignedDetection,
    FrameTrackerState,
    assign_frame_persons,
    assign_output_track_slot,
    finalize_frame_output,
    greedy_nms,
    write_runner_payload,
)
from .weights import resolve_weights

_greedy_nms = greedy_nms
_assign_output_track_slot = assign_output_track_slot


@dataclass
class UltraRunnerConfig:
    """Configuration for Ultralytics frame inference."""

    model_path: str
    image_folder: str
    output_json: str
    device: str = "auto"
    conf: float = 0.3
    iou: float = 0.7
    imgsz: int = 640
    nms_iou_thresh: float = 0.45
    batch_size: int = 8
    max_images: Optional[int] = None
    tracker_backend: str = "internal"
    tracker_name: str = "bytetrack"
    max_persons: int = 2
    enforce_exact_person_count: bool = False
    keep_empty_frames: bool = True
    person_class_id: int = 0
    frame_rate: float = 30.0
    reid_model: str = "osnet"


def _resolve_ultralytics_device(pref: str) -> str:
    dev = resolve_device(pref)
    return "0" if dev == "cuda" else dev


def _pseudo_3d(xy: np.ndarray, conf: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, float)
    return np.hstack(
        [xy, np.zeros((len(xy), 1)), np.asarray(conf, float).reshape(-1, 1)]
    )


def _assign_from_role_indices(
    detections: List[Dict[str, Any]], parent_idx: int, child_idx: int
) -> List[AssignedDetection]:
    return [
        AssignedDetection(
            tid,
            lbl,
            np.asarray(detections[i]["bbox"], float),
            float(detections[i].get("confidence", 1.0)),
            i,
        )
        for tid, lbl, i in ((0, "parent", parent_idx), (1, "child", child_idx))
    ]


def _resolve_role_indices_from_tracker_ids(
    detections: List[Dict[str, Any]],
    tracker_ids: List[int],
    role_by_tracker_id: Dict[int, int],
) -> Tuple[int, int]:
    if len(detections) != 2 or len(tracker_ids) != 2:
        raise ValueError("Expected exactly 2 detections and 2 tracker IDs.")
    r0, r1 = role_by_tracker_id.get(tracker_ids[0]), role_by_tracker_id.get(
        tracker_ids[1]
    )
    if r0 is not None:
        p = 0 if r0 == 0 else 1
    elif r1 is not None:
        p = 1 if r1 == 0 else 0
    else:
        p = int(
            np.argmax(
                [
                    (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])
                    for d in detections
                ]
            )
        )
    role_by_tracker_id[tracker_ids[p]], role_by_tracker_id[tracker_ids[1 - p]] = 0, 1
    return p, 1 - p


def _frame_timestamps(images: List[Path], frame_rate: float) -> List[float]:
    if images:
        idx_map = read_frame_index(images[0].parent, required=False)
        if len(idx_map) >= len(images) and all(
            i in idx_map for i in range(len(images))
        ):
            return [idx_map[i] for i in range(len(images))]
    return [i / frame_rate for i in range(len(images))]


def _run_offline_two_person(
    config: UltraRunnerConfig, images: List[Path], ultra_device: str
) -> Dict[str, Any]:
    from .detection_cache import DEFAULT_CACHE_CONF, build_detection_cache
    from .offline_assoc import AssocConfig, associate_two_people

    if config.max_persons != 2:
        raise ValueError(
            "tracker_backend=offline tracks exactly two people (max_persons=2)."
        )
    device = "cuda:0" if ultra_device == "0" else ultra_device
    cache = build_detection_cache(
        image_paths=images,
        frame_idx=list(range(len(images))),
        timestamp_s=_frame_timestamps(images, config.frame_rate),
        model_path=config.model_path,
        conf=min(config.conf, DEFAULT_CACHE_CONF),
        iou=config.iou,
        imgsz=config.imgsz,
        batch_size=max(config.batch_size, 16),
        device=device,
        person_class_id=config.person_class_id,
        reid_model=config.reid_model,
        progress=True,
    )
    out_path = Path(config.output_json)
    cache.save(out_path.with_name("detections.npz"))
    frames = cache.to_frames()
    assign = associate_two_people(frames, [], AssocConfig())

    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for r in assign.itertuples(index=False):
        kps = frames[int(r.frame_idx)].keypoints[int(r.det_index)]
        by_frame.setdefault(int(r.frame_idx), []).append(
            {
                "track_id": 0 if r.role == "parent" else 1,
                "track_label": r.role,
                "bbox_xyxy": [float(r.x1), float(r.y1), float(r.x2), float(r.y2)],
                "confidence": float(r.conf),
                "keypoints_3d": _pseudo_3d(kps[:, :2], kps[:, 2]).tolist(),
            }
        )
    frame_outputs: List[Dict[str, Any]] = []
    for fidx, img_path in enumerate(images):
        persons = sorted(by_frame.get(fidx, []), key=lambda p: p["track_id"])
        finalize_frame_output(
            frame_outputs,
            fidx,
            img_path.name,
            persons,
            max_persons=config.max_persons,
            enforce_exact_person_count=config.enforce_exact_person_count,
            keep_empty_frames=config.keep_empty_frames,
        )
    return write_runner_payload(
        out_path,
        {
            "runner_config": asdict(config),
            "resolved_device": ultra_device,
            "backend": "ultralytics_pose_offline_two_person",
            "frames": frame_outputs,
        },
    )


def run_ultralytics_pose_on_images(config: UltraRunnerConfig) -> Dict[str, Any]:
    """Run Ultralytics pose model on extracted frames and export tracked outputs."""
    image_folder = Path(config.image_folder)
    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder not found: {image_folder}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required. Install with: pip install ultralytics"
        ) from exc

    if config.max_persons < 1:
        raise ValueError("max_persons must be >= 1")
    if config.tracker_backend not in {"internal", "roboflow", "boxmot", "offline"}:
        raise ValueError(
            f"Invalid tracker_backend '{config.tracker_backend}'. "
            "Expected one of: 'internal', 'roboflow', 'boxmot', 'offline'."
        )
    if config.tracker_backend == "internal" and config.max_persons != 2:
        raise ValueError(
            "tracker_backend=internal currently supports max_persons=2 only."
        )

    ultra_device = _resolve_ultralytics_device(config.device)
    images = iter_image_paths(image_folder, config.max_images)
    if config.tracker_backend == "offline":
        return _run_offline_two_person(config, images, ultra_device)

    model = YOLO(resolve_weights(config.model_path))
    tracker: Optional[TrackerAdapter] = (
        make_tracker(
            config.tracker_backend,
            config.tracker_name,
            float(config.frame_rate),
            ultra_device,
        )
        if config.tracker_backend != "internal"
        else None
    )
    state, frame_outputs, bs = FrameTrackerState(), [], max(1, config.batch_size)

    for start in range(0, len(images), bs):
        batch_paths = images[start : start + bs]
        results = model(
            [str(p) for p in batch_paths],
            conf=config.conf,
            iou=config.iou,
            imgsz=config.imgsz,
            device=ultra_device,
            verbose=False,
        )
        for off, res in enumerate(results):
            fidx, img_path = start + off, batch_paths[off]
            dets: List[Dict[str, Any]] = []
            if res.boxes is not None and res.keypoints is not None:
                bxy = res.boxes.xyxy.cpu().numpy()
                bconf = res.boxes.conf.cpu().numpy()
                kxy = res.keypoints.xy.cpu().numpy()
                kconf = (
                    res.keypoints.conf.cpu().numpy()
                    if res.keypoints.conf is not None
                    else np.ones(kxy.shape[:2])
                )
                cids = (
                    res.boxes.cls.cpu().numpy().astype(int)
                    if getattr(res.boxes, "cls", None) is not None
                    else np.zeros(len(bxy), int)
                )
                valid = np.where(cids == config.person_class_id)[0]
                if valid.size:
                    ranked = valid[np.argsort(bconf[valid])[::-1]]
                    kept = greedy_nms(ranked, bxy, bconf, config.nms_iou_thresh)[
                        : config.max_persons
                    ]
                    dets = [
                        {
                            "bbox": bxy[i].astype(float),
                            "confidence": float(bconf[i]),
                            "pred_keypoints_3d": _pseudo_3d(kxy[i], kconf[i]),
                        }
                        for i in kept
                    ]
            persons = assign_frame_persons(
                dets,
                frame_idx=fidx,
                max_persons=config.max_persons,
                tracker_backend=config.tracker_backend,
                tracker_adapter=tracker,
                state=state,
                image=getattr(res, "orig_img", None),
            )
            finalize_frame_output(
                frame_outputs,
                fidx,
                img_path.name,
                persons,
                max_persons=config.max_persons,
                enforce_exact_person_count=config.enforce_exact_person_count,
                keep_empty_frames=config.keep_empty_frames,
            )

    return write_runner_payload(
        config.output_json,
        {
            "runner_config": asdict(config),
            "resolved_device": ultra_device,
            "backend": "ultralytics_pose",
            "frames": frame_outputs,
        },
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Ultralytics 2D pose backend.")
    add_dataclass_cli_args(
        p,
        UltraRunnerConfig,
        choices={
            "device": ["auto", "cpu", "cuda", "mps"],
            "tracker_backend": ["internal", "roboflow", "boxmot", "offline"],
        },
        bool_opt={"enforce_exact_person_count", "keep_empty_frames"},
        int_opt={"max_images"},
    )
    return p


def main() -> None:
    run_ultralytics_pose_on_images(
        dataclass_from_args(UltraRunnerConfig, build_arg_parser().parse_args())
    )


if __name__ == "__main__":
    main()

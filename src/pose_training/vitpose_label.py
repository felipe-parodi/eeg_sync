"""Top-down ViTPose teacher using GPU crop/DARK batching (reuses topdown_refine)."""

from __future__ import annotations

import argparse
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import (
    add_dataclass_args,
    build_person_record,
    config_from_args,
    resolve_torch_device,
    run_topdown_teacher,
    summarize_labels,
    to_numpy,
    top_person_boxes,
)

DEFAULT_MANIFEST = TRAINING_DATA_DIR / "frame_manifest.csv"
DEFAULT_OUTPUT = TRAINING_DATA_DIR / "pseudo_labels_vitpose.json"
DEFAULT_DETECTOR = "yolo11x-pose.pt"
DEFAULT_VITPOSE = "usyd-community/vitpose-base-simple"
_ALIASES = {"manifest_path": "manifest", "output_path": "output"}
_SKIP = ("det_imgsz", "person_class_id")

__all__ = [
    "VitPoseConfig",
    "boxes_xyxy_to_xywh",
    "top_person_boxes",
    "build_person_record",
    "run_vitpose_labeling",
    "summarize",
    "build_arg_parser",
    "main",
]


@dataclass
class VitPoseConfig:
    """Configuration for the ViTPose top-down labeling stage."""

    manifest_path: Path = DEFAULT_MANIFEST
    output_path: Path = DEFAULT_OUTPUT
    detector_weights: str = DEFAULT_DETECTOR
    vitpose_model: str = DEFAULT_VITPOSE
    det_device: str = "0"
    torch_device: str = "cuda:0"
    det_conf: float = 0.3
    det_imgsz: int = 960
    max_persons: int = 6
    person_class_id: int = 0
    batch_size: int = 16
    boxes_json: Optional[Path] = None


def boxes_xyxy_to_xywh(boxes_xyxy: np.ndarray) -> np.ndarray:
    """Convert xyxy boxes to COCO xywh."""
    b = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    xywh = b.copy()
    xywh[:, 2], xywh[:, 3] = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return xywh


def run_vitpose_labeling(
    config: VitPoseConfig,
    detector: Optional[Any] = None,
    processor: Optional[Any] = None,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Label manifest frames with detector (or cached) boxes + ViTPose keypoints."""
    import torch

    from video_inference.topdown_refine import (
        crop_people,
        decode_heatmaps,
        normalize_crops,
    )

    device = resolve_torch_device(config.torch_device)
    if model is None:
        from transformers import VitPoseForPoseEstimation

        model = (
            VitPoseForPoseEstimation.from_pretrained(config.vitpose_model)
            .to(device)
            .eval()
        )
        if processor is None and not device.startswith("cpu"):
            model = model.to(torch.float16)

    dtype = (
        next(model.parameters()).dtype
        if hasattr(model, "parameters")
        else torch.float32
    )
    needs_ds = "dataset_index" in inspect.signature(model.forward).parameters

    def _ds_kw(n: int) -> Dict[str, Any]:
        return (
            {"dataset_index": torch.zeros(n, dtype=torch.int64, device=device)}
            if needs_ds
            else {}
        )

    def _infer(
        imgs: List[np.ndarray], boxes_list: List[Tuple[np.ndarray, np.ndarray]]
    ) -> List[List[Dict[str, Any]]]:
        if processor is not None:
            out: List[List[Dict[str, Any]]] = []
            for img, (bx, cf) in zip(imgs, boxes_list):
                if not len(bx):
                    out.append([])
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                xywh = boxes_xyxy_to_xywh(bx).tolist()
                inp = processor(rgb, boxes=[xywh], return_tensors="pt").to(device)
                with torch.no_grad():
                    res = model(**inp, **_ds_kw(len(bx)))
                pose = processor.post_process_pose_estimation(res, boxes=[xywh])[0]
                out.append(
                    [
                        build_person_record(
                            bx[j],
                            float(cf[j]),
                            to_numpy(p["keypoints"]),
                            to_numpy(p["scores"]),
                        )
                        for j, p in enumerate(pose[: len(bx)])
                    ]
                )
            return out
        crops, all_bx, counts = [], [], []
        for img, (bx, _) in zip(imgs, boxes_list):
            counts.append(len(bx))
            if len(bx):
                crops.append(crop_people(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), bx))
                all_bx.append(bx)
        if not crops:
            return [[] for _ in imgs]
        cat_bx = np.concatenate(all_bx)
        pixels = normalize_crops(torch.from_numpy(np.concatenate(crops)), device, dtype)
        with torch.no_grad():
            hms = model(pixel_values=pixels, **_ds_kw(len(cat_bx))).heatmaps
        decoded = decode_heatmaps(hms, cat_bx)
        out, cur = [], 0
        for (bx, cf), n in zip(boxes_list, counts):
            k = decoded[cur : cur + n]
            cur += n
            out.append(
                [
                    build_person_record(bx[j], float(cf[j]), k[j, :, :2], k[j, :, 2])
                    for j in range(n)
                ]
            )
        return out

    return run_topdown_teacher(
        config, f"vitpose:{config.vitpose_model}", _infer, detector
    )


def summarize(payload: Dict[str, Any]) -> str:
    """Short summary: frame/instance counts and empty frames."""
    return summarize_labels(payload)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Label frames with detector boxes + ViTPose."
    )
    add_dataclass_args(p, VitPoseConfig(), skip=_SKIP, aliases=_ALIASES)
    return p


def main() -> None:
    cfg = config_from_args(
        VitPoseConfig,
        build_arg_parser().parse_args(),
        skip=_SKIP,
        aliases=_ALIASES,
        path_fields=("boxes_json",),
    )
    payload = run_vitpose_labeling(cfg)
    print(f"Wrote ViTPose labels: {cfg.output_path}\n{summarize(payload)}")


if __name__ == "__main__":
    main()

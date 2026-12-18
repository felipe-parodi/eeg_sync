"""Sapiens (Meta) top-down teacher with BF16 cross-frame batching & sub-pixel decode."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import (
    add_dataclass_args,
    config_from_args,
    resolve_torch_device,
    run_topdown_teacher,
    summarize_labels,
    to_numpy,
)

DEFAULT_MANIFEST = TRAINING_DATA_DIR / "frame_manifest.csv"
DEFAULT_OUTPUT = TRAINING_DATA_DIR / "pseudo_labels_sapiens.json"
DEFAULT_DETECTOR = "yolo11x-pose.pt"
SAPIENS_REPO = "facebook/sapiens-pose-0.6b-torchscript"
MODEL_W, MODEL_H = 768, 1024
HEAT_W, HEAT_H = 192, 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_ALIASES = {"manifest_path": "manifest", "output_path": "output"}
_SKIP = ("detector_weights", "det_conf", "det_imgsz", "person_class_id", "pad")


@dataclass
class SapiensConfig:
    """Configuration for the Sapiens top-down labeling stage."""

    manifest_path: Path = DEFAULT_MANIFEST
    output_path: Path = DEFAULT_OUTPUT
    detector_weights: str = DEFAULT_DETECTOR
    sapiens_repo: str = SAPIENS_REPO
    det_device: str = "0"
    torch_device: str = "cuda:0"
    det_conf: float = 0.3
    det_imgsz: int = 960
    max_persons: int = 4
    person_class_id: int = 0
    pad: float = 1.25
    batch_size: int = 16
    crop_batch_size: int = 16
    boxes_json: Optional[Path] = None


def aspect_affine(bbox: List[float], pad: float) -> np.ndarray:
    """Return 2x3 affine mapping image -> 3:4 model input for a person box."""
    x1, y1, x2, y2 = bbox
    cx, cy, w, h = (x1 + x2) / 2.0, (y1 + y2) / 2.0, (x2 - x1) * pad, (y2 - y1) * pad
    aspect = MODEL_W / MODEL_H
    if w / max(h, 1e-6) > aspect:
        h = w / aspect
    else:
        w = h * aspect
    src = np.array(
        [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx - w / 2, cy + h / 2]],
        np.float32,
    )
    dst = np.array([[0, 0], [MODEL_W, 0], [0, MODEL_H]], np.float32)
    return cv2.getAffineTransform(src, dst)


def preprocess_crop(image_bgr: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Warp+normalize one person crop into a (3, H, W) float array."""
    crop = cv2.warpAffine(image_bgr, affine, (MODEL_W, MODEL_H), flags=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def decode_keypoints(heatmaps: np.ndarray, affine: np.ndarray) -> List[List[float]]:
    """Decode the first 17 heatmaps to COCO-17 image-space keypoints (sub-pixel)."""
    inv = cv2.invertAffineTransform(affine)
    kpts: List[List[float]] = []
    for k in range(17):
        hm = heatmaps[k]
        hh, hw = hm.shape
        hy, hx = divmod(int(np.argmax(hm)), hw)
        dx = (
            0.25 * np.sign(float(hm[hy, hx + 1]) - float(hm[hy, hx - 1]))
            if 0 < hx < hw - 1
            else 0.0
        )
        dy = (
            0.25 * np.sign(float(hm[hy + 1, hx]) - float(hm[hy - 1, hx]))
            if 0 < hy < hh - 1
            else 0.0
        )
        xi, yi = (hx + dx + 0.5) * (MODEL_W / hw), (hy + dy + 0.5) * (MODEL_H / hh)
        ix = inv[0, 0] * xi + inv[0, 1] * yi + inv[0, 2]
        iy = inv[1, 0] * xi + inv[1, 1] * yi + inv[1, 2]
        kpts.append([float(ix), float(iy), float(hm[hy, hx])])
    return kpts


def _repo_pt2(repo: str) -> str:
    from huggingface_hub import list_repo_files

    return next(f for f in list_repo_files(repo) if f.endswith(".pt2"))


def run_sapiens_labeling(
    config: SapiensConfig, detector: Optional[Any] = None, model: Optional[Any] = None
) -> Dict[str, Any]:
    """Label manifest frames with detector (or cached) boxes + BF16 batched Sapiens."""
    import torch

    device = resolve_torch_device(config.torch_device)
    if model is None:
        from huggingface_hub import hf_hub_download

        model = (
            torch.jit.load(
                hf_hub_download(config.sapiens_repo, _repo_pt2(config.sapiens_repo))
            )
            .to(device)
            .eval()
        )

    use_bf16 = device.startswith("cuda") and torch.cuda.is_available()
    crop_bs = max(1, config.crop_batch_size)

    def _infer(
        imgs: List[np.ndarray], boxes_list: List[Tuple[np.ndarray, np.ndarray]]
    ) -> List[List[Dict[str, Any]]]:
        crops, meta = [], []
        for idx, (img, (bx, cf)) in enumerate(zip(imgs, boxes_list)):
            for j in range(len(bx)):
                aff = aspect_affine(bx[j].tolist(), config.pad)
                crops.append(preprocess_crop(img, aff))
                meta.append((idx, bx[j], float(cf[j]), aff))
        out: List[List[Dict[str, Any]]] = [[] for _ in imgs]
        amp = (
            torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        )
        for cs in range(0, len(crops), crop_bs):
            sub = np.stack(crops[cs : cs + crop_bs])
            with torch.no_grad(), amp:
                hms = to_numpy(model(torch.from_numpy(sub).to(device)).float())
            for hm, (idx, bx, cf, aff) in zip(hms, meta[cs : cs + crop_bs]):
                out[idx].append(
                    {
                        "bbox_xyxy": [float(v) for v in bx],
                        "box_conf": cf,
                        "keypoints": decode_keypoints(hm, aff),
                    }
                )
        return out

    return run_topdown_teacher(
        config, f"sapiens:{config.sapiens_repo}", _infer, detector
    )


def summarize(payload: Dict[str, Any]) -> str:
    """Short summary: frame/instance counts and empty frames."""
    return summarize_labels(payload)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Label frames with Sapiens pose.")
    add_dataclass_args(p, SapiensConfig(), skip=_SKIP, aliases=_ALIASES)
    return p


def main() -> None:
    cfg = config_from_args(
        SapiensConfig,
        build_arg_parser().parse_args(),
        skip=_SKIP,
        aliases=_ALIASES,
        path_fields=("boxes_json",),
    )
    payload = run_sapiens_labeling(cfg)
    print(f"Wrote Sapiens labels: {cfg.output_path}\n{summarize(payload)}")


if __name__ == "__main__":
    main()

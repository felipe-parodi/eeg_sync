"""Run PaGE gaze target estimation on video frames with precomputed head boxes."""

from __future__ import annotations

import argparse
import contextlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from gaze_analysis._runner import (
    BaseGazeConfig,
    add_common_gaze_args,
    collect_gaze_rows,
    config_from_args,
    heatmap_peak,  # noqa: F401
    prepare_gaze_inputs,
    resolve_device,
    run_batched_gaze,
    write_gaze_outputs,
)

PAGE_MODELS = {
    "page-vits": "Octopus1/page-vits",
    "page-vitsplus": "Octopus1/page-vitsplus",
    "page-vitb": "Octopus1/page-vitb",
    "page-vithplus": "Octopus1/page-vithplus",
}
DEFAULT_PAGE_MODEL = "page-vitb"
PAGE_WEIGHTS_REVISIONS = {"page-vitb": "b991d8bcb2890a97db611a2080ca250ecd943952"}
PAGE_CODE_REVISION = "7147c67c440a110f050eb1017de50c7a1925c496"
SCENE_SIZE, HEAD_SIZE = (512, 512), (256, 256)
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class PageConfig(BaseGazeConfig):
    """Configuration for PaGE inference on one camera."""

    model_name: str = DEFAULT_PAGE_MODEL
    batch_size: int = 32


def pixel_head_box(
    norm_box: Sequence[float], width: int, height: int
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[float, float, float, float]]]:
    """Convert normalized ``[0, 1]`` head box to clipped pixel & normalized boxes."""
    if not all(np.isfinite(norm_box)):
        return None
    if norm_box[0] >= 1 or norm_box[1] >= 1 or norm_box[2] <= 0 or norm_box[3] <= 0:
        return None
    x1 = max(0, min(width - 1, int(round(norm_box[0] * width))))
    y1 = max(0, min(height - 1, int(round(norm_box[1] * height))))
    x2 = max(0, min(width, int(round(norm_box[2] * width))))
    y2 = max(0, min(height, int(round(norm_box[3] * height))))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2), (x1 / width, y1 / height, x2 / width, y2 / height)


def _normalize(rgb: np.ndarray) -> np.ndarray:
    arr = (rgb.astype(np.float32) / 255.0 - IMAGE_MEAN) / IMAGE_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def _read_rgb(frame_path: Path) -> np.ndarray:
    bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read frame image: {frame_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resize(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)


def prepare_frame(
    frame_path: Path, norm_boxes: Sequence[Sequence[float]]
) -> Tuple[np.ndarray, List[np.ndarray], List[Optional[Tuple[float, ...]]]]:
    """Load one frame via cv2 and return normalized scene and head crops."""
    rgb = _read_rgb(frame_path)
    h, w = rgb.shape[:2]
    scene = _normalize(_resize(rgb, SCENE_SIZE))
    heads, boxes = [], []
    for nb in norm_boxes:
        parsed = pixel_head_box(nb, w, h)
        if parsed is None:
            crop, box = rgb, None
        else:
            x1, y1, x2, y2 = parsed[0]
            crop, box = rgb[y1:y2, x1:x2], parsed[1]
        boxes.append(box)
        heads.append(_normalize(_resize(crop, HEAD_SIZE)))
    return scene, heads, boxes


def _read_frame_uint8(
    frame_path: Path, norm_boxes: Sequence[Sequence[float]]
) -> Tuple[np.ndarray, List[np.ndarray], List[Tuple[float, ...]], List[int]]:
    rgb = _read_rgb(frame_path)
    h, w = rgb.shape[:2]
    heads, boxes, kept = [], [], []
    for i, nb in enumerate(norm_boxes):
        parsed = pixel_head_box(nb, w, h)
        if parsed is None:
            continue
        x1, y1, x2, y2 = parsed[0]
        heads.append(_resize(rgb[y1:y2, x1:x2], HEAD_SIZE))
        boxes.append(parsed[1])
        kept.append(i)
    return rgb, heads, boxes, kept


def load_page_model(model_name: str, device: str) -> Any:
    """Load a PaGE checkpoint at its pinned revision."""
    from transformers import AutoModel
    from transformers.utils import logging as hf_logging

    repo = PAGE_MODELS.get(model_name, model_name)
    old = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model = AutoModel.from_pretrained(
                repo,
                revision=PAGE_WEIGHTS_REVISIONS.get(model_name),
                code_revision=PAGE_CODE_REVISION,
                trust_remote_code=True,
            )
    finally:
        hf_logging.set_verbosity(old)
    return model.eval().to(device)


def run_page_inference(config: PageConfig) -> Dict[str, Any]:
    """Run PaGE gaze estimation on all frames for one camera."""
    import torch
    from torch.nn.functional import interpolate

    _, out_dir, w, h, head_df, fpaths = prepare_gaze_inputs(config)
    device = resolve_device(config.device)
    is_cuda = str(device).startswith("cuda")
    use_half = config.half and is_cuda
    bsz = max(1, config.batch_size)
    groups = {int(k): g for k, g in head_df.groupby("frame_idx", sort=True)}
    fids = sorted(groups)
    box_cols = ["head_x1", "head_y1", "head_x2", "head_y2"]
    base: Dict[str, Any] = {
        "model_name": config.model_name,
        "model_revision": PAGE_WEIGHTS_REVISIONS.get(config.model_name),
        "code_revision": PAGE_CODE_REVISION,
        "device": device,
        "half": use_half,
        "batch_size": bsz,
        "frame_size": [w, h],
        "total_frames": len(fids),
    }
    if not fids:
        return write_gaze_outputs(
            out_dir, config, [], [], [], {**base, "inference_seconds": 0.0}
        )

    print(f"Loading PaGE model '{config.model_name}' on {device}...")
    model = load_page_model(config.model_name, device)
    mean_t = torch.tensor(IMAGE_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGE_STD, device=device).view(1, 3, 1, 1)

    def _to_dev_norm(arr: np.ndarray, size: Tuple[int, int] | None) -> Any:
        t = torch.from_numpy(arr)
        t = t.pin_memory().to(device, non_blocking=True) if is_cuda else t.to(device)
        t = t.permute(0, 3, 1, 2).float().div_(255.0)
        if size is not None and tuple(t.shape[-2:]) != size:
            t = interpolate(t, size=size, mode="bilinear", align_corners=False)
        return (t - mean_t) / std_t

    def _infer(
        batch: List[int], prepped: List[Any]
    ) -> Tuple[List[dict], List[np.ndarray], List[str]]:
        keep = [j for j, item in enumerate(prepped) if item[3]]
        if not keep:
            return [], [], []
        scenes = [prepped[j][0] for j in keep]
        if len({s.shape for s in scenes}) > 1:
            scenes = [_resize(s, SCENE_SIZE) for s in scenes]
        head_stack = np.stack([hd for j in keep for hd in prepped[j][1]])
        inputs = {
            "images": _to_dev_norm(np.stack(scenes), SCENE_SIZE),
            "head_images": [_to_dev_norm(head_stack, None)],
            "bboxes": [prepped[j][2] for j in keep],
        }
        ac = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_half
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), ac:
            out = model(inputs)
        rows, hms, keys = [], [], []
        ios = out.get("inout")
        for oi, j in enumerate(keep):
            hm_np = out["heatmap"][oi].float().cpu().numpy()
            io_np = ios[oi].float().cpu().numpy() if ios is not None else None
            r, hm, k = collect_gaze_rows(
                groups[batch[j]].iloc[prepped[j][3]], hm_np, io_np
            )
            rows.extend(r)
            hms.extend(hm)
            keys.extend(k)
        return rows, hms, keys

    print(f"Running PaGE on {len(fids)} frames (batch_size={bsz})...")

    def _prep(f: int) -> Any:
        return _read_frame_uint8(fpaths[f], groups[f][box_cols].to_numpy())

    rows, hms, keys, elapsed = run_batched_gaze(fids, bsz, _prep, _infer)
    return write_gaze_outputs(
        out_dir,
        config,
        rows,
        hms,
        keys,
        {**base, "inference_seconds": round(elapsed, 1)},
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for PaGE gaze inference."""
    p = argparse.ArgumentParser(
        prog="gaze-infer", description="Run PaGE gaze estimation."
    )
    add_common_gaze_args(p, default_model=DEFAULT_PAGE_MODEL, default_batch_size=32)
    return p


def main() -> None:
    """CLI entry point for PaGE gaze inference."""
    run_page_inference(config_from_args(PageConfig, build_arg_parser().parse_args()))


if __name__ == "__main__":
    main()

"""Runtime integration wrapper for SAM-3D-Body submodule."""

from __future__ import annotations

import argparse
import os
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .device import (
    add_dataclass_cli_args,
    dataclass_from_args,
    resolve_device,
    resolve_inference_mode,
)
from .frames import iter_image_paths
from .tracking import (
    TwoPersonTrackerState,
    assign_two_person_tracks,
    write_runner_payload,
)

SUBMODULE_ROOT = Path(
    os.environ.get(
        "EEG_SYNC_SAM3D_ROOT",
        str(Path(__file__).resolve().parents[2] / "third_party" / "sam-3d-body"),
    )
)


@dataclass
class RunnerConfig:
    """Configuration for a SAM-3D frame inference run."""

    checkpoint_path: str
    mhr_path: str
    image_folder: str
    output_json: str
    device: str = "auto"
    inference_mode: str = "auto"
    detector_name: str = "sam3"
    bbox_thresh: float = 0.5
    max_images: Optional[int] = None
    use_mask: bool = False


def _ensure_submodule_importable() -> None:
    if not SUBMODULE_ROOT.exists():
        raise FileNotFoundError(
            f"SAM-3D submodule not found at {SUBMODULE_ROOT}.\n"
            "Run: git submodule update --init third_party/sam-3d-body\n"
            "Or set EEG_SYNC_SAM3D_ROOT."
        )
    if str(SUBMODULE_ROOT) not in sys.path:
        sys.path.insert(0, str(SUBMODULE_ROOT))


def _patch_cpu_device_paths(model: Any) -> None:
    """Replace upstream CUDA-hardcoded ``get_ray_condition`` with a device-aware version."""

    def _get_ray_condition_cpu_safe(self, batch):  # noqa: ANN001
        import torch

        b, n, _, h, w = batch["img"].shape
        dev = batch["img"].device
        xs, ys = torch.meshgrid(
            torch.arange(w, device=dev), torch.arange(h, device=dev), indexing="xy"
        )
        grid = torch.stack([xs, ys], dim=2)[None, None].repeat(b, n, 1, 1, 1)
        scale = batch["affine_trans"][:, :, None, None, [0, 1], [0, 1]]
        trans = batch["affine_trans"][:, :, None, None, [0, 1], [2, 2]]
        grid = (grid - trans) / scale
        grid = (grid - batch["cam_int"][:, None, None, None, [0, 1], [2, 2]]) / batch[
            "cam_int"
        ][:, None, None, None, [0, 1], [0, 1]]
        return grid.permute(0, 1, 4, 2, 3).to(batch["img"].dtype)

    model.get_ray_condition = types.MethodType(_get_ray_condition_cpu_safe, model)


def _patch_estimator_device_transfers(
    resolved_device: str, estimator_module: Any | None = None
) -> None:
    """Remap upstream ``recursive_to(batch, 'cuda*')`` calls to ``resolved_device``."""
    if estimator_module is None:
        import sam_3d_body.sam_3d_body_estimator as estimator_module  # type: ignore
    orig = estimator_module.recursive_to

    def _recursive_to_runtime_device(batch, target_device):  # noqa: ANN001
        if str(target_device).startswith("cuda"):
            target_device = resolved_device
        return orig(batch, target_device)

    estimator_module.recursive_to = _recursive_to_runtime_device


def _build_estimator(config: RunnerConfig) -> tuple[Any, str, str]:
    _ensure_submodule_importable()
    import torch
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    from tools.build_detector import HumanDetector

    device = resolve_device(config.device)
    mode = resolve_inference_mode(device, config.inference_mode)
    _patch_estimator_device_transfers(device)
    tdev = torch.device(device)
    model, model_cfg = load_sam_3d_body(
        config.checkpoint_path, device=tdev, mhr_path=config.mhr_path
    )
    if device != "cuda":
        _patch_cpu_device_paths(model)
    est = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=HumanDetector(name=config.detector_name, device=tdev),
        human_segmentor=None,
        fov_estimator=None,
    )
    return est, device, mode


def run_sam3d_on_images(config: RunnerConfig) -> Dict[str, Any]:
    """Run SAM-3D-Body on an image folder and export per-frame person outputs."""
    image_folder = Path(config.image_folder)
    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder not found: {image_folder}")
    estimator, dev, mode = _build_estimator(config)
    state: Optional[TwoPersonTrackerState] = None
    frame_outputs: List[Dict[str, Any]] = []
    for fidx, img_path in enumerate(iter_image_paths(image_folder, config.max_images)):
        preds = estimator.process_one_image(
            str(img_path),
            bbox_thr=config.bbox_thresh,
            use_mask=config.use_mask and dev == "cuda",
            inference_type=mode,
        )
        if len(preds) < 2:
            continue
        top2 = sorted(
            preds,
            key=lambda d: max(0.0, d["bbox"][2] - d["bbox"][0])
            * max(0.0, d["bbox"][3] - d["bbox"][1]),
            reverse=True,
        )[:2]
        rows = [
            {
                "bbox": np.asarray(d["bbox"], float),
                "confidence": float(d.get("mask_score", 1.0)),
                "pred_keypoints_3d": np.asarray(d["pred_keypoints_3d"], float),
            }
            for d in top2
        ]
        assigned, state = assign_two_person_tracks(rows, state=state)
        persons = [
            {
                "track_id": a.track_id,
                "track_label": a.track_label,
                "bbox_xyxy": a.bbox.tolist(),
                "confidence": a.confidence,
                "keypoints_3d": rows[a.detection_index]["pred_keypoints_3d"].tolist(),
            }
            for a in assigned
        ]
        frame_outputs.append(
            {"frame_idx": fidx, "image_name": img_path.name, "persons": persons}
        )
    return write_runner_payload(
        config.output_json,
        {
            "runner_config": asdict(config),
            "resolved_device": dev,
            "resolved_inference_mode": mode,
            "frames": frame_outputs,
        },
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run SAM-3D-Body on image frames.")
    add_dataclass_cli_args(
        p,
        RunnerConfig,
        choices={
            "device": ["auto", "cpu", "cuda", "mps"],
            "inference_mode": ["auto", "full", "body"],
        },
        int_opt={"max_images"},
    )
    return p


def main() -> None:
    run_sam3d_on_images(
        dataclass_from_args(RunnerConfig, build_arg_parser().parse_args())
    )


if __name__ == "__main__":
    main()

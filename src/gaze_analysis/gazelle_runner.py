"""Run Gaze-LLE gaze estimation on video frames with precomputed head bboxes."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from gaze_analysis._runner import (
    BaseGazeConfig,
    add_common_gaze_args,
    collect_gaze_rows,
    config_from_args,
    prepare_gaze_inputs,
    run_batched_gaze,
    subsample_frame_indices,  # noqa: F401
    write_gaze_outputs,
)
from gaze_analysis._runner import (
    find_frame_paths as _find_frame_paths,  # noqa: F401
)
from gaze_analysis._runner import (
    resolve_device as _resolve_device,
)

GAZELLE_MODELS = (
    "gazelle_dinov2_vitb14",
    "gazelle_dinov2_vitl14",
    "gazelle_dinov2_vitb14_inout",
    "gazelle_dinov2_vitl14_inout",
    "gazelle_dinov2_vitb14_inout_childplay",
    "gazelle_dinov2_vitl14_inout_childplay",
)


@dataclass
class GazelleConfig(BaseGazeConfig):
    """Configuration for Gaze-LLE inference on one camera."""

    model_name: str = "gazelle_dinov2_vitl14_inout"
    batch_size: int = 16


def _load_gazelle_model(model_name: str, device: str) -> Tuple[Any, Any]:
    import torch

    model, tfm = torch.hub.load(
        "fkryan/gazelle", model_name, pretrained=True, source="github"
    )
    return model.to(device).eval(), tfm


def _load_frame_image(frame_path: Path, transform: Any) -> Any:
    from PIL import Image

    with Image.open(frame_path) as img:
        return transform(img.convert("RGB"))


def run_gazelle_inference(config: GazelleConfig) -> Dict[str, Any]:
    """Run Gaze-LLE gaze estimation on all frames for one camera."""
    import torch

    cfg, out_dir, _, _, head_df, fpaths = prepare_gaze_inputs(config)
    device = _resolve_device(config.device)
    is_cuda = str(device).startswith("cuda")
    use_half = config.half and is_cuda
    bsz = max(1, config.batch_size)
    groups = {int(k): g for k, g in head_df.groupby("frame_idx", sort=True)}
    fids = sorted(groups)
    base: Dict[str, Any] = {
        "model_name": config.model_name,
        "device": device,
        "batch_size": bsz,
        "gaze_fps": config.gaze_fps or cfg.frame_rate,
        "half_precision": use_half,
        "total_frames": len(fids),
    }
    if not fids:
        return write_gaze_outputs(out_dir, config, [], [], [], base)

    print(f"Loading Gazelle model '{config.model_name}' on {device}...")
    model, tfm = _load_gazelle_model(config.model_name, device)
    box_cols = ["head_x1", "head_y1", "head_x2", "head_y2"]

    def _infer(
        batch: List[int], imgs: List[Any]
    ) -> Tuple[List[dict], List[np.ndarray], List[str]]:
        bboxes = [
            [tuple(b) for b in groups[f][box_cols].to_numpy(float)] for f in batch
        ]
        t = torch.stack(imgs)
        t = t.pin_memory().to(device, non_blocking=True) if is_cuda else t.to(device)
        ac = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_half
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), ac:
            out = model({"images": t, "bboxes": bboxes})
        rows, hms, keys = [], [], []
        ios = out.get("inout")
        for i, fi in enumerate(batch):
            hm_np = out["heatmap"][i].float().cpu().numpy()
            io_np = ios[i].float().cpu().numpy() if ios is not None else None
            r, hm, k = collect_gaze_rows(groups[fi], hm_np, io_np)
            rows.extend(r)
            hms.extend(hm)
            keys.extend(k)
        return rows, hms, keys

    print(f"Running Gazelle on {len(fids)} frames (batch_size={bsz})...")

    def _prep(f: int) -> Any:
        return _load_frame_image(fpaths[f], tfm)

    rows, hms, keys, _ = run_batched_gaze(fids, bsz, _prep, _infer, log_every=10)
    return write_gaze_outputs(out_dir, config, rows, hms, keys, base)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Gaze-LLE gaze inference."""
    p = argparse.ArgumentParser(
        prog="gaze-infer-gazelle", description="Run Gaze-LLE gaze estimation."
    )
    add_common_gaze_args(
        p,
        default_model="gazelle_dinov2_vitl14_inout",
        default_batch_size=16,
        model_choices=GAZELLE_MODELS,
        half_flags=("--full-precision", "--no-half"),
    )
    return p


def main() -> None:
    """CLI entry point for Gaze-LLE gaze inference."""
    run_gazelle_inference(
        config_from_args(GazelleConfig, build_arg_parser().parse_args())
    )


if __name__ == "__main__":
    main()

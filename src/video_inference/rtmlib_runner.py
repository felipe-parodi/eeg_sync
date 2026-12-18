"""RTMLib pose inference runner with 2D (Body) and 3D (Wholebody3d) support."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .device import add_dataclass_cli_args, dataclass_from_args, resolve_device
from .frames import iter_image_paths
from .trackers import TrackerAdapter, make_tracker
from .tracking import (
    FrameTrackerState,
    assign_frame_persons,
    finalize_frame_output,
    write_runner_payload,
)

_COCO17 = slice(0, 17)


@dataclass
class RtmlibRunnerConfig:
    """Configuration for RTMLib frame inference."""

    image_folder: str
    output_json: str
    device: str = "auto"
    backend: str = "onnxruntime"
    mode: str = "balanced"
    mode_3d: bool = True
    kpt_thr: float = 0.3
    max_persons: int = 2
    max_images: Optional[int] = None
    keep_empty_frames: bool = True
    enforce_exact_person_count: bool = False
    tracker_backend: str = "internal"
    tracker_name: str = "bytetrack"
    frame_rate: float = 30.0


def _resolve_rtmlib_device(device_preference: str) -> str:
    """Map device convention to onnxruntime/rtmlib (MPS falls back to CPU)."""
    return "cuda" if resolve_device(device_preference) == "cuda" else "cpu"


def _bbox_from_keypoints_2d(
    kpts_2d: np.ndarray,
    expansion: float = 1.1,
    scores: Optional[np.ndarray] = None,
    kpt_thr: float = 0.0,
) -> List[float]:
    """Derive a positive-area xyxy bounding box from visible 2D keypoints."""
    pts = np.asarray(kpts_2d, float)
    if scores is not None and np.any(valid := np.asarray(scores, float) > kpt_thr):
        pts = pts[valid]
    x1, x2 = float(pts[:, 0].min()), float(pts[:, 0].max())
    y1, y2 = float(pts[:, 1].min()), float(pts[:, 1].max())
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw, hh = max((x2 - x1) / 2.0 * expansion, 0.5), max(
        (y2 - y1) / 2.0 * expansion, 0.5
    )
    return [cx - hw, cy - hh, cx + hw, cy + hh]


def run_rtmlib_pose_on_images(config: RtmlibRunnerConfig) -> Dict[str, Any]:
    """Run rtmlib (Wholebody3d or Body) on extracted frames and export COCO-17 outputs."""
    image_folder = Path(config.image_folder)
    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder not found: {image_folder}")
    try:
        from rtmlib import Body, Wholebody3d  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "rtmlib is required. Install with: pip install rtmlib"
        ) from exc

    if config.max_persons < 1:
        raise ValueError("max_persons must be >= 1")
    if config.tracker_backend not in {"internal", "roboflow", "boxmot"}:
        raise ValueError(f"Unsupported tracker_backend '{config.tracker_backend}'.")
    if config.tracker_backend == "internal" and config.max_persons != 2:
        raise ValueError(
            "tracker_backend=internal currently supports max_persons=2 only."
        )

    dev = _resolve_rtmlib_device(config.device)
    model = (Wholebody3d if config.mode_3d else Body)(
        mode=config.mode, backend=config.backend, device=dev
    )
    tracker: Optional[TrackerAdapter] = (
        make_tracker(
            config.tracker_backend, config.tracker_name, float(config.frame_rate), dev
        )
        if config.tracker_backend != "internal"
        else None
    )

    import cv2

    state, frame_outputs = FrameTrackerState(), []
    for fidx, img_path in enumerate(iter_image_paths(image_folder, config.max_images)):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"WARNING: Could not read {img_path.name}, skipping.")
            continue
        if config.mode_3d:
            k3d, scores, _, k2d = model(frame)
        else:
            k2d, scores = model(frame)
            k3d = None

        dets: List[Dict[str, Any]] = []
        if isinstance(scores, np.ndarray) and scores.size > 0:
            if scores.ndim == 1:
                scores = scores[None, :]
            if k2d.ndim == 2:
                k2d = k2d[None, :]
            if k3d is not None and k3d.ndim == 2:
                k3d = k3d[None, :]
            for p in range(scores.shape[0]):
                kp2 = np.asarray(k2d[p][_COCO17], float)
                sc = np.clip(np.asarray(scores[p][_COCO17], float), 0.0, 1.0)
                above = sc[sc > config.kpt_thr]
                z = (
                    np.asarray(k3d[p][_COCO17, 2], float)
                    if (config.mode_3d and k3d is not None)
                    else np.zeros(len(kp2))
                )
                dets.append(
                    {
                        "bbox": _bbox_from_keypoints_2d(
                            kp2, scores=sc, kpt_thr=config.kpt_thr
                        ),
                        "confidence": (
                            float(np.mean(above)) if above.size else float(np.mean(sc))
                        ),
                        "pred_keypoints_3d": np.column_stack(
                            [kp2[:, 0], kp2[:, 1], z, sc]
                        ).tolist(),
                    }
                )
            dets.sort(key=lambda d: d["confidence"], reverse=True)
            dets = dets[: config.max_persons]

        persons = assign_frame_persons(
            dets,
            frame_idx=fidx,
            max_persons=config.max_persons,
            tracker_backend=config.tracker_backend,
            tracker_adapter=tracker,
            state=state,
            image=frame,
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
            "resolved_device": dev,
            "backend": "rtmlib_wholebody3d" if config.mode_3d else "rtmlib_body",
            "frames": frame_outputs,
        },
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run rtmlib pose backend on image frames.")
    add_dataclass_cli_args(
        p,
        RtmlibRunnerConfig,
        choices={
            "device": ["auto", "cpu", "cuda", "mps"],
            "backend": ["onnxruntime", "opencv", "openvino"],
            "mode": ["performance", "balanced", "lightweight"],
            "tracker_backend": ["internal", "roboflow", "boxmot"],
        },
        bool_opt={"mode_3d", "keep_empty_frames", "enforce_exact_person_count"},
        int_opt={"max_images"},
    )
    return p


def main() -> None:
    run_rtmlib_pose_on_images(
        dataclass_from_args(RtmlibRunnerConfig, build_arg_parser().parse_args())
    )


if __name__ == "__main__":
    main()

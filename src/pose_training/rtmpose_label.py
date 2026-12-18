"""RTMPose (rtmlib) teacher: architecturally-independent COCO-17 pose source."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import (
    add_dataclass_args,
    config_from_args,
    load_manifest,
    make_frame_record,
    read_bgr_safe,
    summarize_labels,
    write_label_payload,
)
from .boxes import clean_detection_boxes, dedup_persons_oks

DEFAULT_MANIFEST = TRAINING_DATA_DIR / "frame_manifest.csv"
DEFAULT_OUTPUT = TRAINING_DATA_DIR / "pseudo_labels_rtmpose.json"
_ALIASES = {"manifest_path": "manifest", "output_path": "output"}
_SKIP = ("conf_floor", "min_mean_score", "expansion")


@dataclass
class RtmposeConfig:
    """Configuration for the RTMPose (rtmlib) labeling stage."""

    manifest_path: Path = DEFAULT_MANIFEST
    output_path: Path = DEFAULT_OUTPUT
    mode: str = "performance"
    backend: str = "onnxruntime"
    device: str = "cuda"
    conf_floor: float = 0.3
    min_mean_score: float = 0.3
    expansion: float = 1.15
    max_persons: int = 4


def bbox_from_keypoints(
    keypoints_xy: np.ndarray, scores: np.ndarray, conf_floor: float, expansion: float
) -> List[float]:
    """Derive an xyxy box from confident keypoints, with padding."""
    kxy = np.asarray(keypoints_xy, dtype=float).reshape(-1, 2)
    sc = np.asarray(scores, dtype=float).reshape(-1)
    pts = kxy[sc >= conf_floor] if (sc >= conf_floor).sum() >= 2 else kxy
    x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) / 2.0 * expansion, (y1 - y0) / 2.0 * expansion
    return [float(cx - hw), float(cy - hh), float(cx + hw), float(cy + hh)]


def build_person_record(
    keypoints_xy: np.ndarray, scores: np.ndarray, conf_floor: float, expansion: float
) -> Dict[str, Any]:
    """Build one person record from RTMPose keypoints + scores."""
    kxy = np.asarray(keypoints_xy, dtype=float).reshape(-1, 2)
    sc = np.asarray(scores, dtype=float).reshape(-1)
    return {
        "bbox_xyxy": bbox_from_keypoints(kxy, sc, conf_floor, expansion),
        "box_conf": float(sc.mean()),
        "box_conf_source": "kpt_mean",
        "keypoints": [[float(x), float(y), float(s)] for (x, y), s in zip(kxy, sc)],
    }


def top_persons_by_score(scores: np.ndarray, max_persons: int) -> List[int]:
    """Return indices of the top ``max_persons`` detections by mean score."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return []
    means = scores.reshape(scores.shape[0], -1).mean(axis=1)
    return [int(i) for i in np.argsort(means)[::-1][:max_persons]]


def run_rtmpose_labeling(
    config: RtmposeConfig, model: Optional[Any] = None
) -> Dict[str, Any]:
    """Label every manifest frame with rtmlib Body (RTMDet + RTMPose)."""
    rows = load_manifest(config.manifest_path)
    if model is None:
        import torch  # noqa: F401
        from rtmlib import Body

        model = Body(mode=config.mode, backend=config.backend, device=config.device)

    records: List[Dict[str, Any]] = []
    for row in rows:
        im = read_bgr_safe(row["frame_path"])
        if im is None:
            records.append(make_frame_record(row, None, None, []))
            continue
        h, w = im.shape[:2]
        kpts, scores = (np.asarray(v, dtype=float) for v in model(im))
        cands = [
            build_person_record(kpts[i], scores[i], config.conf_floor, config.expansion)
            for i in range(len(scores))
            if scores[i].size and scores[i].mean() >= config.min_mean_score
        ]
        ps: List[Dict[str, Any]] = []
        if cands:
            kept = clean_detection_boxes(
                np.array([c["bbox_xyxy"] for c in cands], float),
                np.array([c["box_conf"] for c in cands], float),
            )
            ps = dedup_persons_oks([cands[i] for i in kept])[: config.max_persons]
        records.append(make_frame_record(row, w, h, ps))
    return write_label_payload(config, f"rtmpose:{config.mode}", records)


def summarize(payload: Dict[str, Any]) -> str:
    """Short summary: frame/instance counts and empty frames."""
    return summarize_labels(payload)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Label frames with rtmlib RTMPose.")
    add_dataclass_args(p, RtmposeConfig(), skip=_SKIP, aliases=_ALIASES)
    return p


def main() -> None:
    cfg = config_from_args(
        RtmposeConfig, build_arg_parser().parse_args(), skip=_SKIP, aliases=_ALIASES
    )
    payload = run_rtmpose_labeling(cfg)
    print(f"Wrote RTMPose labels: {cfg.output_path}\n{summarize(payload)}")


if __name__ == "__main__":
    main()

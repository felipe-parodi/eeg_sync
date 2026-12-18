"""Evaluate a trained pose student against the baseline portal model."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import load_yolo
from .coco import SKELETON_EDGES
from .dataset import save_dual_hist_figure
from .pseudo_label import _result_to_arrays, extract_persons

DEFAULT_DATA_YAML = TRAINING_DATA_DIR / "yolo" / "data.yaml"
DEFAULT_OUT_DIR = TRAINING_DATA_DIR / "eval"
STOCK_WEIGHTS = "yolo11l-pose.pt"
_IMG_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class EvalConfig:
    """Configuration for the evaluation stage."""

    new_weights: str
    old_weights: str = STOCK_WEIGHTS
    data_yaml: Path = DEFAULT_DATA_YAML
    out_dir: Path = DEFAULT_OUT_DIR
    split: str = "test"
    imgsz: int = 960
    device: str = "0"
    conf: float = 0.25
    max_persons: int = 6


def collect_pred_confidences(
    results: List[Any], max_persons: int
) -> Dict[str, List[float]]:
    """Collect instance and head/limb keypoint confidences from predictions."""
    inst, head, limb = [], [], []
    for res in results:
        for p in extract_persons(*_result_to_arrays(res), max_persons):
            inst.append(p["box_conf"])
            for idx, (_, _, c) in enumerate(p["keypoints"]):
                (head if idx < 5 else limb).append(c)
    return {"instance_conf": inst, "head_kpt_conf": head, "limb_kpt_conf": limb}


def model_pred_confidences(
    weights: str,
    frame_paths: List[str],
    imgsz: int,
    device: str,
    conf: float,
    max_persons: int,
    batch_size: int = 16,
    model: Optional[Any] = None,
) -> Dict[str, List[float]]:
    """Run a model over frames and collect its prediction confidences."""
    m = load_yolo(weights, model)
    out: Dict[str, List[float]] = {
        "instance_conf": [],
        "head_kpt_conf": [],
        "limb_kpt_conf": [],
    }
    kw = dict(imgsz=imgsz, conf=conf, device=device, verbose=False)
    for start in range(0, len(frame_paths), batch_size):
        stats = collect_pred_confidences(
            m(frame_paths[start : start + batch_size], **kw), max_persons
        )
        for k in out:
            out[k].extend(stats[k])
    return out


def validate_on_split(
    weights: str,
    data_yaml: Path,
    split: str,
    imgsz: int,
    device: str,
    model: Optional[Any] = None,
) -> Dict[str, float]:
    """Run Ultralytics val on a split and return key pose/box metrics."""
    m = load_yolo(weights, model).val(
        data=str(data_yaml), split=split, imgsz=imgsz, device=device, verbose=False
    )
    pose, box = getattr(m, "pose", None), getattr(m, "box", None)
    return {
        "pose_map50_95": float(getattr(pose, "map", float("nan"))),
        "pose_map50": float(getattr(pose, "map50", float("nan"))),
        "box_map50_95": float(getattr(box, "map", float("nan"))),
        "box_map50": float(getattr(box, "map50", float("nan"))),
    }


def _hstack_labeled(
    left: np.ndarray, right: np.ndarray, left_label: str, right_label: str
) -> np.ndarray:
    """Stack two frames horizontally with a labeled banner on top."""
    h = min(left.shape[0], right.shape[0])
    lf = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h))
    rf = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h))
    body = np.hstack([lf, rf])
    banner = np.full((34, body.shape[1], 3), 20, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for text, x in ((left_label, 10), (right_label, lf.shape[1] + 10)):
        cv2.putText(banner, text, (x, 24), font, 0.7, (255, 255, 255), 2)
    return np.vstack([banner, body])


def _draw_pose(image: np.ndarray, persons: List[Dict[str, Any]]) -> np.ndarray:
    """Draw boxes and COCO-17 skeletons for a list of person records."""
    cols = [(0, 128, 255), (255, 160, 0), (0, 220, 0), (180, 0, 255)]
    out = image.copy()
    for idx, p in enumerate(persons):
        c = cols[idx % len(cols)]
        x1, y1, x2, y2 = (int(v) for v in p["bbox_xyxy"])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        kp = p["keypoints"]
        for x, y, conf in kp:
            if conf >= 0.3:
                cv2.circle(out, (int(x), int(y)), 3, c, -1)
        for a, b in SKELETON_EDGES:
            if kp[a][2] >= 0.3 and kp[b][2] >= 0.3:
                p1, p2 = (int(kp[a][0]), int(kp[a][1])), (int(kp[b][0]), int(kp[b][1]))
                cv2.line(out, p1, p2, c, 2)
    return out


def _predict_persons(
    model: Any, frame: Any, config: EvalConfig
) -> List[Dict[str, Any]]:
    """Predict persons on one frame (BGR array or path) and return person records."""
    kw = dict(imgsz=config.imgsz, conf=config.conf, device=config.device, verbose=False)
    return extract_persons(
        *_result_to_arrays(model(frame, **kw)[0]), config.max_persons
    )


def render_overlay_comparison(
    config: EvalConfig,
    video_path: Path,
    start_s: float,
    seconds: float,
    out_path: Path,
    out_fps: float = 6.0,
    old_model: Optional[Any] = None,
    new_model: Optional[Any] = None,
) -> Path:
    """Render an old-vs-new side-by-side overlay clip from a held-out video."""
    old_m = load_yolo(config.old_weights, old_model)
    new_m = load_yolo(config.new_weights, new_model)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / out_fps)))
    start_f, end_f = int(start_s * src_fps), int((start_s + seconds) * src_fps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer: Optional[cv2.VideoWriter] = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    for fi in range(start_f, end_f):
        ok, frame = cap.read()
        if not ok:
            break
        if (fi - start_f) % step != 0:
            continue
        panel = _hstack_labeled(
            _draw_pose(frame, _predict_persons(old_m, frame, config)),
            _draw_pose(frame, _predict_persons(new_m, frame, config)),
            "OLD (stock yolo11l-pose)",
            "NEW (trained student)",
        )
        if writer is None:
            h, w = panel.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, src_fps / step, (w, h))
        writer.write(panel)
    cap.release()
    if writer is not None:
        writer.release()
    return out_path


def plot_confidence_comparison(
    old_stats: Dict[str, List[float]],
    new_stats: Dict[str, List[float]],
    out_dir: Path,
) -> Path:
    """Plot old-vs-new instance and keypoint confidence distributions."""
    old_k = old_stats["head_kpt_conf"] + old_stats["limb_kpt_conf"]
    new_k = new_stats["head_kpt_conf"] + new_stats["limb_kpt_conf"]
    panels = [
        {
            "data": [old_stats["instance_conf"], new_stats["instance_conf"]],
            "bins": 30,
            "label": ["old", "new"],
            "color": ["#888888", "#1f77b4"],
            "title": "Instance confidence (held-out)",
        },
        {
            "data": [old_k, new_k],
            "bins": 30,
            "label": ["old", "new"],
            "color": ["#888888", "#117733"],
            "title": "Keypoint confidence (held-out)",
        },
    ]
    return save_dual_hist_figure(panels, out_dir, "confidence_comparison")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate student vs baseline pose model.")
    p.add_argument("--new-weights", required=True, type=str)
    p.add_argument("--old-weights", default=STOCK_WEIGHTS, type=str)
    p.add_argument("--data-yaml", default=str(DEFAULT_DATA_YAML), type=str)
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), type=str)
    p.add_argument("--split", default="test", type=str)
    p.add_argument("--imgsz", default=960, type=int)
    p.add_argument("--device", default="0", type=str)
    p.add_argument("--overlay-video", action="append", default=None, type=str)
    p.add_argument("--overlay-start-frac", default=0.4, type=float)
    p.add_argument("--overlay-seconds", default=20.0, type=float)
    p.add_argument("--no-confidence-plot", action="store_true")
    return p


def main() -> None:
    a = build_arg_parser().parse_args()
    cfg = EvalConfig(
        a.new_weights,
        a.old_weights,
        Path(a.data_yaml),
        Path(a.out_dir),
        a.split,
        a.imgsz,
        a.device,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    old_m, new_m = load_yolo(cfg.old_weights), load_yolo(cfg.new_weights)
    metrics = {
        "old": validate_on_split(
            cfg.old_weights, cfg.data_yaml, cfg.split, cfg.imgsz, cfg.device, old_m
        ),
        "new": validate_on_split(
            cfg.new_weights, cfg.data_yaml, cfg.split, cfg.imgsz, cfg.device, new_m
        ),
    }
    (cfg.out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print("Metrics (held-out participants):\n" + json.dumps(metrics, indent=2))

    if not a.no_confidence_plot:
        sdir = cfg.data_yaml.parent / "images" / cfg.split
        paths = (
            [str(p) for p in sorted(sdir.iterdir()) if p.suffix.lower() in _IMG_EXTS]
            if sdir.exists()
            else []
        )
        if paths:
            kw = dict(
                imgsz=cfg.imgsz,
                device=cfg.device,
                conf=cfg.conf,
                max_persons=cfg.max_persons,
            )
            os_ = model_pred_confidences(cfg.old_weights, paths, model=old_m, **kw)
            ns_ = model_pred_confidences(cfg.new_weights, paths, model=new_m, **kw)
            print(
                f"Wrote confidence comparison: {plot_confidence_comparison(os_, ns_, cfg.out_dir)}"
            )

    for video in a.overlay_video or []:
        vp = Path(video)
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open overlay video: {vp}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        start_s = (cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps) * a.overlay_start_frac
        cap.release()
        out = cfg.out_dir / f"overlay_{vp.stem}.mp4"
        render_overlay_comparison(
            cfg, vp, start_s, a.overlay_seconds, out, old_model=old_m, new_model=new_m
        )
        print(f"Wrote overlay clip: {out}")


if __name__ == "__main__":
    main()

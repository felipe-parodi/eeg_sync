"""Two-way teacher fusion (yolo11x-pose + ViTPose) with optimal box matching."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import norm_frame_path
from .boxes import box_iou
from .fuse_multi import _clip01, index_frames_by_path, write_fused_payload
from .pose_sanity import CleanConfig, clean_frame

DEFAULT_XPOSE = TRAINING_DATA_DIR / "pseudo_labels_raw.json"
DEFAULT_VITPOSE = TRAINING_DATA_DIR / "pseudo_labels_vitpose.json"
DEFAULT_OUTPUT = TRAINING_DATA_DIR / "pseudo_labels_fused.json"

__all__ = [
    "FuseConfig",
    "box_iou",
    "fuse_keypoint",
    "fuse_keypoints",
    "fuse_frame",
    "fuse_label_files",
    "summarize",
    "build_arg_parser",
    "main",
]


@dataclass
class FuseConfig:
    """Configuration for 2-way label fusion."""

    match_iou: float = 0.5
    max_persons: int = 4
    conf_floor: float = 0.3
    agree_frac: float = 0.05
    agree_boost: float = 1.1
    disagree_penalty: float = 0.25


def fuse_keypoint(
    vit: List[float], xp: List[float], box_diag: float, cfg: FuseConfig
) -> List[float]:
    """Fuse one keypoint from ViTPose (primary) and x-pose (verifier)."""
    vx, vy, vc = vit[0], vit[1], _clip01(vit[2])
    px, py, pc = xp[0], xp[1], _clip01(xp[2])
    v_ok, p_ok = vc >= cfg.conf_floor, pc >= cfg.conf_floor
    if v_ok and p_ok:
        if hypot(vx - px, vy - py) / max(box_diag, 1e-6) <= cfg.agree_frac:
            w = vc + pc
            c = min(1.0, max(vc, pc) * cfg.agree_boost)
            return [(vx * vc + px * pc) / w, (vy * vc + py * pc) / w, c]
        return [vx, vy, vc * cfg.disagree_penalty]
    return [vx, vy, vc] if v_ok else ([px, py, pc] if p_ok else [0.0, 0.0, 0.0])


def fuse_keypoints(
    vit_kpts: Optional[List[List[float]]],
    xp_kpts: Optional[List[List[float]]],
    box_diag: float,
    cfg: FuseConfig,
) -> List[List[float]]:
    """Fuse all 17 keypoints; if one source is missing, return the other."""
    if vit_kpts is None:
        return xp_kpts or []
    if xp_kpts is None:
        return vit_kpts
    return [fuse_keypoint(v, p, box_diag, cfg) for v, p in zip(vit_kpts, xp_kpts)]


def fuse_frame(
    xpose_persons: List[Dict[str, Any]],
    vitpose_persons: List[Dict[str, Any]],
    cfg: FuseConfig,
) -> List[Dict[str, Any]]:
    """Optimally match persons across the two teachers by IoU and fuse them."""
    fused, used_vp, used_xp = [], set(), set()
    if vitpose_persons and xpose_persons:
        mat = np.array(
            [
                [box_iou(v["bbox_xyxy"], x["bbox_xyxy"]) for x in xpose_persons]
                for v in vitpose_persons
            ],
            dtype=float,
        )
        for r, c in zip(*linear_sum_assignment(-mat)):
            if mat[r, c] < cfg.match_iou:
                continue
            used_vp.add(int(r))
            used_xp.add(int(c))
            vp, xp = vitpose_persons[r], xpose_persons[c]
            box = [(vp["bbox_xyxy"][i] + xp["bbox_xyxy"][i]) / 2.0 for i in range(4)]
            diag = hypot(box[2] - box[0], box[3] - box[1]) + 1e-6
            fused.append(
                {
                    "bbox_xyxy": box,
                    "box_conf": max(_clip01(vp["box_conf"]), _clip01(xp["box_conf"])),
                    "keypoints": fuse_keypoints(
                        vp["keypoints"], xp["keypoints"], diag, cfg
                    ),
                    "n_teachers": 2,
                }
            )
    fused.extend(v for i, v in enumerate(vitpose_persons) if i not in used_vp)
    fused.extend(x for i, x in enumerate(xpose_persons) if i not in used_xp)
    fused.sort(key=lambda p: p["box_conf"], reverse=True)
    return fused[: cfg.max_persons]


def fuse_label_files(
    xpose_payload: Dict[str, Any],
    vitpose_payload: Dict[str, Any],
    cfg: FuseConfig,
    clean_cfg: Optional[CleanConfig] = None,
    apply_clean: bool = True,
) -> Dict[str, Any]:
    """Fuse two full pseudo-label payloads keyed by resolved frame path."""
    vit_by_path = index_frames_by_path(vitpose_payload)
    clean = clean_cfg if clean_cfg is not None else CleanConfig()
    frames: List[Dict[str, Any]] = []
    for xf in xpose_payload["frames"]:
        vf = vit_by_path.get(norm_frame_path(xf["frame_path"]))
        ps = fuse_frame(xf["persons"], vf["persons"] if vf else [], cfg)
        if apply_clean and xf.get("width") and xf.get("height"):
            ps = clean_frame(ps, int(xf["width"]), int(xf["height"]), clean)
        frames.append({**xf, "persons": ps})
    t_a = xpose_payload.get("teacher", "yolo11x-pose")
    t_b = vitpose_payload.get("teacher", "vitpose")
    return {
        "teacher": f"fused:{t_a}+{t_b}",
        "fuse_config": vars(cfg),
        "cleaned": apply_clean,
        "frames": frames,
    }


def summarize(payload: Dict[str, Any]) -> str:
    """Short summary of the fused label set."""
    frames = payload["frames"]
    counts: Dict[int, int] = {}
    for f in frames:
        n = len(f["persons"])
        counts[n] = counts.get(n, 0) + 1
    inst = sum(len(f["persons"]) for f in frames)
    return (
        f"Frames: {len(frames)}; instances: {inst}; empty: {counts.get(0, 0)}; "
        f"persons-per-frame: {dict(sorted(counts.items()))}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fuse yolo11x-pose and ViTPose labels.")
    p.add_argument("--xpose", default=str(DEFAULT_XPOSE), type=str)
    p.add_argument("--vitpose", default=str(DEFAULT_VITPOSE), type=str)
    p.add_argument("--output", default=str(DEFAULT_OUTPUT), type=str)
    p.add_argument("--max-persons", default=4, type=int)
    p.add_argument("--agree-frac", default=0.05, type=float)
    p.add_argument("--disagree-penalty", default=0.25, type=float)
    return p


def main() -> None:
    a = build_arg_parser().parse_args()
    cfg = FuseConfig(
        max_persons=a.max_persons,
        agree_frac=a.agree_frac,
        disagree_penalty=a.disagree_penalty,
    )
    xp = json.loads(Path(a.xpose).read_text(encoding="utf-8"))
    vp = json.loads(Path(a.vitpose).read_text(encoding="utf-8"))
    fused = fuse_label_files(xp, vp, cfg)
    write_fused_payload(Path(a.output), fused)
    print(f"Wrote fused labels: {a.output}\n{summarize(fused)}")


if __name__ == "__main__":
    main()

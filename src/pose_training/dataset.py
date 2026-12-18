"""QC, filtering, and YOLO pose dataset export for teacher pseudo-labels."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

from video_inference.paths import TRAINING_DATA_DIR

from ._teachers import add_dataclass_args, config_from_args
from .coco import FLIP_IDX, KEYPOINT_NAMES, NUM_KEYPOINTS

DEFAULT_RAW = TRAINING_DATA_DIR / "pseudo_labels_raw.json"
DEFAULT_DATASET_ROOT = TRAINING_DATA_DIR / "yolo"
DEFAULT_PLOT_DIR = TRAINING_DATA_DIR / "qc"
SPLITS = ("train", "val", "test")
_FILTER_SKIP = (
    "kpt_bbox_margin_frac",
    "min_box_area_frac",
    "max_box_area_frac",
    "max_aspect_ratio",
    "confirmed_min_teachers",
)


@dataclass
class FilterConfig:
    """Thresholds for automatic pseudo-label filtering."""

    instance_conf_thresh: float = 0.5
    kpt_conf_thresh: float = 0.3
    min_box_px: float = 20.0
    min_visible_kpts: int = 5
    kpt_bbox_margin_frac: float = 0.2
    min_box_area_frac: float = 0.004
    max_box_area_frac: float = 0.97
    max_aspect_ratio: float = 4.0
    drop_frame_on_dropped_confirmed: bool = True
    confirmed_min_teachers: int = 2


def load_raw(path: Path) -> Dict[str, Any]:
    """Load the raw teacher pseudo-label JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def filter_frame(frame: Dict[str, Any], cfg: FilterConfig) -> Dict[str, Any]:
    """Apply confidence, visibility, in-frame, and geometry filters to one frame."""
    w, h = float(frame["width"]), float(frame["height"])
    kept: List[Dict[str, Any]] = []
    for p in frame["persons"]:
        if p["box_conf"] < cfg.instance_conf_thresh:
            continue
        x1, y1, x2, y2 = p["bbox_xyxy"]
        x1, x2 = max(0.0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(h, max(y1, y2))
        bw, bh = x2 - x1, y2 - y1
        if bw < cfg.min_box_px or bh < cfg.min_box_px:
            continue
        if not cfg.min_box_area_frac <= (bw * bh) / (w * h) <= cfg.max_box_area_frac:
            continue
        if max(bw / bh, bh / bw) > cfg.max_aspect_ratio:
            continue
        mx, my = cfg.kpt_bbox_margin_frac * bw, cfg.kpt_bbox_margin_frac * bh
        kpts, vis = [], 0
        for x, y, c in p["keypoints"]:
            ok = (
                c >= cfg.kpt_conf_thresh
                and x1 - mx <= x <= x2 + mx
                and y1 - my <= y <= y2 + my
                and 0.0 <= x <= w
                and 0.0 <= y <= h
            )
            kpts.append([float(x), float(y), 2.0] if ok else [0.0, 0.0, 0.0])
            vis += int(ok)
        if vis < cfg.min_visible_kpts:
            continue
        rec: Dict[str, Any] = {
            "bbox_xyxy": [x1, y1, x2, y2],
            "box_conf": float(p["box_conf"]),
            "keypoints": kpts,
        }
        if "n_teachers" in p:
            rec["n_teachers"] = int(p["n_teachers"])
        kept.append(rec)
    return {**frame, "persons": kept}


def _should_drop_frame(
    raw: Dict[str, Any], filt: Dict[str, Any], cfg: FilterConfig
) -> bool:
    if not filt["persons"]:
        return True
    if not cfg.drop_frame_on_dropped_confirmed:
        return False
    m = cfg.confirmed_min_teachers
    return sum(p.get("n_teachers", 0) >= m for p in filt["persons"]) < sum(
        p.get("n_teachers", 0) >= m for p in raw["persons"]
    )


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def to_yolo_label_lines(frame: Dict[str, Any]) -> List[str]:
    """Render a filtered frame's persons as YOLO pose label lines."""
    w, h = float(frame["width"]), float(frame["height"])
    lines: List[str] = []
    for p in frame["persons"]:
        x1, y1, x2, y2 = p["bbox_xyxy"]
        box = [
            (x1 + x2) / (2.0 * w),
            (y1 + y2) / (2.0 * h),
            (x2 - x1) / w,
            (y2 - y1) / h,
        ]
        fields = ["0"] + [f"{_clamp01(v):.6f}" for v in box]
        for x, y, v in p["keypoints"]:
            if v > 0:
                fields += [
                    f"{_clamp01(x / w):.6f}",
                    f"{_clamp01(y / h):.6f}",
                    str(int(v)),
                ]
            else:
                fields += ["0.000000", "0.000000", "0"]
        lines.append(" ".join(fields))
    return lines


def export_dataset(
    payload: Dict[str, Any], dataset_root: Path, cfg: FilterConfig
) -> Dict[str, Dict[str, int]]:
    """Filter frames and write a clean YOLO pose dataset (clearing stale dirs/caches)."""
    root = Path(dataset_root)
    summary = {s: {"frames": 0, "instances": 0} for s in SPLITS}
    for sub in ("images", "labels"):
        for s in SPLITS:
            d = root / sub / s
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    for cf in (root / "labels").glob("*.cache"):
        cf.unlink(missing_ok=True)

    for frame in payload["frames"]:
        split = frame.get("split", "train")
        if split not in summary:
            continue
        filt = filter_frame(frame, cfg)
        if _should_drop_frame(frame, filt, cfg):
            continue
        src = Path(frame["frame_path"])
        shutil.copyfile(src, root / "images" / split / src.name)
        txt = "\n".join(to_yolo_label_lines(filt)) + "\n"
        (root / "labels" / split / f"{src.stem}.txt").write_text(txt, encoding="utf-8")
        summary[split]["frames"] += 1
        summary[split]["instances"] += len(filt["persons"])

    _write_data_yaml(root)
    return summary


def _write_data_yaml(root: Path) -> None:
    lines = [
        f"path: {root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"kpt_shape: [{NUM_KEYPOINTS}, 3]",
        f"flip_idx: {FLIP_IDX}",
        "",
        "names:",
        "  0: person",
        "",
        "# Keypoint order (COCO-17): " + ", ".join(KEYPOINT_NAMES),
    ]
    (root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_confidences(payload: Dict[str, Any]) -> Dict[str, List[float]]:
    """Gather instance and head/limb per-keypoint confidences for plotting/QC."""
    inst, head, limb = [], [], []
    for frame in payload["frames"]:
        for p in frame["persons"]:
            inst.append(float(p["box_conf"]))
            for idx, (_, _, c) in enumerate(p["keypoints"]):
                (head if idx < 5 else limb).append(float(c))
    return {"instance_conf": inst, "head_kpt_conf": head, "limb_kpt_conf": limb}


def save_dual_hist_figure(
    panels: Sequence[Dict[str, Any]], out_dir: Path, stem: str
) -> Path:
    """Render a 2-panel confidence histogram figure to PNG and SVG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.titlesize": 14,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, sp in zip(axes, panels):
        ax.hist(
            sp["data"],
            bins=sp.get("bins", 40),
            range=(0, 1),
            label=sp.get("label"),
            color=sp["color"],
        )
        if sp.get("vline") is not None:
            ax.axvline(sp["vline"], color="#d62728", linestyle="--", linewidth=2)
        ax.set_title(sp["title"])
        ax.set_xlabel("confidence")
        if sp.get("ylabel"):
            ax.set_ylabel(sp["ylabel"])
        if sp.get("label"):
            ax.legend()
    fig.tight_layout()
    png = out / f"{stem}.png"
    fig.savefig(png)
    fig.savefig(out / f"{stem}.svg")
    plt.close(fig)
    return png


def plot_confidence_distributions(
    payload: Dict[str, Any], cfg: FilterConfig, out_dir: Path
) -> Path:
    """Render the teacher confidence distributions to PNG and SVG."""
    c = collect_confidences(payload)
    p0 = {
        "data": c["instance_conf"],
        "color": "#1f77b4",
        "vline": cfg.instance_conf_thresh,
        "title": "Teacher instance (box) confidence",
        "ylabel": "instances",
    }
    p1 = {
        "data": [c["head_kpt_conf"], c["limb_kpt_conf"]],
        "color": ["#117733", "#882255"],
        "label": ["head (kp 0-4)", "limbs (kp 5-16)"],
        "vline": cfg.kpt_conf_thresh,
        "title": "Teacher per-keypoint confidence",
        "ylabel": "keypoints",
    }
    return save_dual_hist_figure([p0, p1], out_dir, "teacher_confidence_distribution")


def summarize_export(summary: Dict[str, Dict[str, int]]) -> str:
    """Render the export summary as a short human-readable string."""
    lines = ["Exported YOLO pose dataset:"]
    for s in SPLITS:
        c = summary.get(s, {"frames": 0, "instances": 0})
        lines.append(f"  {s}: {c['frames']} frames, {c['instances']} instances")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Filter labels and export YOLO pose dataset."
    )
    p.add_argument("--raw", default=str(DEFAULT_RAW), type=str)
    p.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT), type=str)
    p.add_argument("--plot-dir", default=str(DEFAULT_PLOT_DIR), type=str)
    add_dataclass_args(p, FilterConfig(), skip=_FILTER_SKIP)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = config_from_args(FilterConfig, args, skip=_FILTER_SKIP)
    payload = load_raw(Path(args.raw))
    png = plot_confidence_distributions(payload, cfg, Path(args.plot_dir))
    print(f"Wrote confidence figure: {png}")
    print(summarize_export(export_dataset(payload, Path(args.dataset_root), cfg)))


if __name__ == "__main__":
    main()

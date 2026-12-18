"""Fine-tune a YOLO11 pose student on the teacher-labeled dataset."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2

from video_inference.paths import RUNS_DIR, TRAINING_DATA_DIR

from ._teachers import add_dataclass_args, config_from_args, load_yolo

DEFAULT_DATA_YAML = TRAINING_DATA_DIR / "yolo" / "data.yaml"
DEFAULT_PROJECT = RUNS_DIR
DEFAULT_BASE_WEIGHTS = "yolo11l-pose.pt"


def augmentation_transforms() -> list:
    """Domain-matched, pixel-only Albumentations for compressed GoPro footage."""
    import albumentations as A  # noqa: N812

    interp = {"downscale": cv2.INTER_AREA, "upscale": cv2.INTER_LINEAR}
    return [
        A.Downscale(scale_range=(0.25, 0.75), interpolation_pair=interp, p=0.3),
        A.ImageCompression(quality_range=(30, 80), p=0.3),
        A.MotionBlur(blur_limit=7, p=0.2),
        A.ToGray(p=0.1),
        A.ChannelDropout(p=0.05),
        A.GaussNoise(std_range=(0.01, 0.05), p=0.1),
    ]


def install_custom_albumentations() -> Any:
    """Patch Ultralytics Albumentations.__init__ to use augmentation_transforms()."""
    import ultralytics.data.augment as aug

    orig = aug.Albumentations.__init__
    if getattr(orig, "_eeg_sync_custom", False):
        return getattr(orig, "_eeg_sync_orig", orig)
    custom = augmentation_transforms()

    def patched(self, p: float = 1.0, transforms: list | None = None) -> None:
        orig(self, p=p, transforms=transforms if transforms is not None else custom)

    patched._eeg_sync_custom, patched._eeg_sync_orig = True, orig
    aug.Albumentations.__init__ = patched
    return orig


@dataclass
class TrainConfig:
    """Configuration for student fine-tuning."""

    data_yaml: Path = DEFAULT_DATA_YAML
    base_weights: str = DEFAULT_BASE_WEIGHTS
    epochs: int = 40
    imgsz: int = 960
    batch: int = 16
    device: str = "0"
    project: Path = DEFAULT_PROJECT
    name: str = "student_l"
    patience: int = 15
    workers: int = 8
    seed: int = 0
    freeze: int = 10
    mosaic: float = 0.0
    optimizer: str = "AdamW"
    lr0: float = 0.001
    cos_lr: bool = True
    warmup_bias_lr: float = 0.01
    augment: bool = True
    degrees: float = 8.0
    perspective: float = 0.0005


def _resolve_save_dir(model: Any, results: Any) -> Path:
    for src in (results, getattr(model, "trainer", None)):
        if getattr(src, "save_dir", None) is not None:
            return Path(src.save_dir)
    raise RuntimeError("Could not resolve the training save directory")


def train_student(config: TrainConfig, model: Optional[Any] = None) -> Path:
    """Fine-tune the student model and return the path to ``best.pt``."""
    model = load_yolo(config.base_weights, model)
    orig_alb = install_custom_albumentations() if config.augment else None
    kw = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in asdict(config).items()
        if k not in ("data_yaml", "base_weights", "augment")
    }
    try:
        res = model.train(
            data=str(config.data_yaml),
            pretrained=True,
            exist_ok=True,
            verbose=True,
            **kw,
        )
    finally:
        if orig_alb is not None:
            import ultralytics.data.augment as aug

            aug.Albumentations.__init__ = orig_alb
    return _resolve_save_dir(model, res) / "weights" / "best.pt"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine-tune a YOLO11 pose student.")
    add_dataclass_args(p, TrainConfig())
    return p


def main() -> None:
    cfg = config_from_args(TrainConfig, build_arg_parser().parse_args())
    print(f"Best checkpoint: {train_student(cfg)}")


if __name__ == "__main__":
    main()

"""Per-camera cache of every person detection (box, keypoints, appearance)."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from video_inference.weights import resolve_weights

DEFAULT_CACHE_CONF = 0.05
DEFAULT_SIGLIP2_MODEL = "google/siglip2-base-patch16-naflex"
DEFAULT_PERSON_PROMPTS = (
    "a photo of a real human person",
    "a photo of an adult parent or child",
)
DEFAULT_CLUTTER_PROMPTS = (
    "a coat or jacket hanging on a chair",
    "a curtain, wall, or empty furniture with no person",
    "a blurry lens artifact or background clutter",
)
_CACHE_FIELDS = (
    "frame_idx",
    "timestamp_s",
    "offsets",
    "boxes",
    "conf",
    "keypoints",
    "embeddings",
)


@dataclass
class DetCache:
    """Flat-array detection cache for one camera (frame ``i`` is ``offsets[i]:offsets[i+1]``)."""

    frame_idx: np.ndarray
    timestamp_s: np.ndarray
    offsets: np.ndarray
    boxes: np.ndarray
    conf: np.ndarray
    keypoints: np.ndarray
    embeddings: np.ndarray
    image_size: tuple[int, int]

    @property
    def n_frames(self) -> int:
        return len(self.frame_idx)

    def frame_dets(self, i: int) -> slice:
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            **{k: getattr(self, k) for k in _CACHE_FIELDS},
            image_size=np.asarray(self.image_size),
        )

    @classmethod
    def load(cls, path: Path) -> DetCache:
        with np.load(path) as data:
            w, h = (int(v) for v in data["image_size"])
            return cls(
                **{k: np.array(data[k]) for k in _CACHE_FIELDS}, image_size=(w, h)
            )

    def to_frames(self, conf_min: float = 0.0) -> list:
        from video_inference.offline_assoc import FrameDetections

        frames = []
        for i in range(self.n_frames):
            sl = self.frame_dets(i)
            keep = np.arange(sl.start, sl.stop)
            keep = keep[self.conf[keep] >= conf_min]
            frames.append(
                FrameDetections(
                    int(self.frame_idx[i]),
                    float(self.timestamp_s[i]),
                    self.boxes[keep],
                    self.conf[keep],
                    self.keypoints[keep],
                    self.embeddings[keep],
                )
            )
        return frames


def _l2_normalize(feats: np.ndarray) -> np.ndarray:
    arr = np.asarray(feats, np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)


def _extract_rgb_crops(
    images: Sequence[np.ndarray],
    boxes: Sequence[np.ndarray],
    fallback_hw: tuple[int, int] = (256, 128),
) -> list[np.ndarray]:
    import cv2

    crops: list[np.ndarray] = []
    for image, fboxes in zip(images, boxes):
        h, w = image.shape[:2]
        for b in fboxes:
            x1, y1, x2, y2 = np.round(b).astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            crops.append(
                cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                if x2 > x1 and y2 > y1
                else np.zeros((*fallback_hw, 3), np.uint8)
            )
    return crops


class SigLIP2ReIDBackend:
    """Zero-shot SigLIP 2 ReID & optional tracklet clutter-scoring backend."""

    def __init__(
        self,
        model_id: str = DEFAULT_SIGLIP2_MODEL,
        device: str = "cpu",
        half: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.dtype = (
            torch.float16
            if (half and str(device).startswith("cuda"))
            else torch.float32
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = (
            AutoModel.from_pretrained(model_id)
            .to(device=device, dtype=self.dtype)
            .eval()
        )
        self.embed_dim = int(
            getattr(self.model.config.vision_config, "hidden_size", 768)
        )
        self._text_cache: dict[tuple[str, ...], Any] = {}

    def embed_rgb_crops(self, crops_rgb: Sequence[np.ndarray]) -> np.ndarray:
        if not crops_rgb:
            return np.zeros((0, self.embed_dim), np.float32)
        import torch
        from PIL import Image

        inputs = {
            k: v.to(self.device)
            for k, v in self.processor(
                images=[Image.fromarray(c) for c in crops_rgb], return_tensors="pt"
            ).items()
        }
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            feats = self.model.get_image_features(**inputs)
        return _l2_normalize(feats.float().cpu().numpy())

    def score_clutter(
        self,
        crops_rgb: Sequence[np.ndarray],
        person_prompts: Sequence[str] = DEFAULT_PERSON_PROMPTS,
        clutter_prompts: Sequence[str] = DEFAULT_CLUTTER_PROMPTS,
    ) -> np.ndarray:
        """Return per-crop probability ``[0, 1]`` that the crop is a real person."""
        if not crops_rgb:
            return np.zeros((0,), np.float32)
        import torch

        key = tuple(person_prompts) + tuple(clutter_prompts)
        if (tf := self._text_cache.get(key)) is None:
            t_in = {
                k: v.to(self.device)
                for k, v in self.processor(
                    text=list(key), padding="max_length", return_tensors="pt"
                ).items()
            }
            with torch.inference_mode():
                raw_tf = self.model.get_text_features(**t_in).float()
                tf = raw_tf / raw_tf.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            self._text_cache[key] = tf
        logits = (
            torch.from_numpy(self.embed_rgb_crops(crops_rgb)).to(self.device) @ tf.T
        )
        if (scale := getattr(self.model, "logit_scale", None)) is not None:
            logits = logits * scale.exp().float()
        if (bias := getattr(self.model, "logit_bias", None)) is not None:
            probs = torch.sigmoid(logits + bias.float())
        else:
            probs = torch.softmax(logits, dim=-1)
        p_pers = probs[:, : len(person_prompts)].max(dim=-1).values
        p_clut = probs[:, len(person_prompts) :].max(dim=-1).values
        return (
            (p_pers / (p_pers + p_clut).clamp(min=1e-12))
            .cpu()
            .numpy()
            .astype(np.float32)
        )


def make_reid_backend(
    reid_model: str = "osnet", device: str = "cpu", half: bool = False
) -> Any:
    """Create a ReID backend: ``'osnet'``, ``'clip_market1501.pt'``, or ``'siglip2'``."""
    name = (reid_model or "osnet").strip()
    if name.lower() == "siglip2" or "siglip" in name.lower():
        return SigLIP2ReIDBackend(
            DEFAULT_SIGLIP2_MODEL if name.lower() == "siglip2" else name, device, half
        )
    from boxmot.reid.core.reid import ReID

    weights = None if name.lower() in {"", "osnet", "default"} else Path(name)
    return ReID(path=weights, device=device, half=half).model


def _reid_from_rgb_crops(reid: Any, crops_rgb: Sequence[np.ndarray]) -> np.ndarray:
    if isinstance(reid, SigLIP2ReIDBackend):
        return reid.embed_rgb_crops(crops_rgb)
    if not crops_rgb:
        return np.zeros((0, 512), np.float32)
    import torch

    prepped = [reid.preprocess_fn(c, reid.input_shape) for c in crops_rgb]
    dtype = torch.half if getattr(reid, "half", False) else torch.float
    with torch.inference_mode():
        batch = torch.from_numpy(np.stack(prepped)).to(
            reid.device, dtype=dtype, non_blocking=True
        )
        batch = (batch.permute(0, 3, 1, 2) / 255.0 - reid.mean_array) / reid.std_array
        feats = reid.inference_postprocess(
            reid.forward(reid.inference_preprocess(batch))
        )
    return _l2_normalize(feats)


def batch_reid_features(
    reid: Any, images: Sequence[np.ndarray], boxes: Sequence[np.ndarray]
) -> np.ndarray:
    """Compute L2-normalized ReID embeddings for all boxes across a batch of BGR frames."""
    return _reid_from_rgb_crops(
        reid,
        _extract_rgb_crops(images, boxes, getattr(reid, "input_shape", (256, 128))),
    )


def build_detection_cache(
    image_paths: Sequence[Path],
    frame_idx: Sequence[int],
    timestamp_s: Sequence[float],
    model_path: str | Path,
    conf: float = DEFAULT_CACHE_CONF,
    imgsz: int = 960,
    batch_size: int = 32,
    device: str = "cuda:0",
    half: bool = True,
    progress: bool = False,
    *,
    iou: float = 0.7,
    person_class_id: int = 0,
    reid_model: str = "osnet",
) -> DetCache:
    """Run YOLO pose + pluggable ReID over frames and return a :class:`DetCache`."""
    import cv2
    from ultralytics import YOLO

    use_half = half and str(device).startswith("cuda")
    use_bg = not str(device).startswith("mps")
    model = YOLO(resolve_weights(model_path))
    reid = make_reid_backend(reid_model, device, use_half)
    paths, offsets, boxes, confs, kpts, embs = list(image_paths), [0], [], [], [], []
    image_size, fallback_hw = (0, 0), getattr(reid, "input_shape", (256, 128))
    chunks = [paths[s : s + batch_size] for s in range(0, len(paths), batch_size)]
    step = max(1, len(chunks) // 10)

    def _read_one(p: Path) -> np.ndarray:
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"Could not read frame image: {p}")
        return img

    with (
        ThreadPoolExecutor(max_workers=8) as io_pool,
        ThreadPoolExecutor(max_workers=1) as reid_pool,
    ):
        pending_io = (
            io_pool.submit(lambda c: list(io_pool.map(_read_one, c)), chunks[0])
            if chunks
            else None
        )
        pending_reid: list[Future[np.ndarray]] = []
        for n in range(len(chunks)):
            images = pending_io.result()
            if n + 1 < len(chunks):
                pending_io = io_pool.submit(
                    lambda c: list(io_pool.map(_read_one, c)), chunks[n + 1]
                )
            results = model(
                images,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=device,
                half=use_half,
                verbose=False,
                classes=[person_class_id],
            )
            chunk_boxes = []
            for img, res in zip(images, results):
                image_size = (img.shape[1], img.shape[0])
                if res.boxes is None or len(res.boxes) == 0:
                    b, c, k = (
                        np.zeros((0, 4), np.float32),
                        np.zeros(0, np.float32),
                        np.zeros((0, 17, 3), np.float32),
                    )
                else:
                    b = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                    c = res.boxes.conf.cpu().numpy().astype(np.float32)
                    kxy = res.keypoints.xy.cpu().numpy()
                    kc = (
                        res.keypoints.conf.cpu().numpy()
                        if res.keypoints.conf is not None
                        else np.ones(kxy.shape[:2], np.float32)
                    )
                    k = np.concatenate([kxy, kc[..., None]], axis=-1).astype(np.float32)
                chunk_boxes.append(b)
                boxes.append(b)
                confs.append(c)
                kpts.append(k.reshape(-1, 17, 3))
                offsets.append(offsets[-1] + len(b))
            crops_rgb = _extract_rgb_crops(images, chunk_boxes, fallback_hw)
            del images
            if use_bg:
                if pending_reid:
                    embs.append(pending_reid.pop(0).result())
                pending_reid.append(
                    reid_pool.submit(_reid_from_rgb_crops, reid, crops_rgb)
                )
            else:
                embs.append(_reid_from_rgb_crops(reid, crops_rgb))
            if progress and (n + 1) % step == 0:
                print(
                    f"[detect] {min(len(paths), (n + 1) * batch_size)}/{len(paths)} frames",
                    flush=True,
                )
        for fut in pending_reid:
            embs.append(fut.result())

    dim = max(
        (e.shape[1] for e in embs if e.size), default=getattr(reid, "embed_dim", 512)
    )
    return DetCache(
        np.asarray(frame_idx),
        np.asarray(timestamp_s, float),
        np.asarray(offsets),
        np.concatenate(boxes) if boxes else np.zeros((0, 4), np.float32),
        np.concatenate(confs) if confs else np.zeros(0, np.float32),
        np.concatenate(kpts) if kpts else np.zeros((0, 17, 3), np.float32),
        (
            np.concatenate([e.reshape(-1, dim) for e in embs])
            if embs
            else np.zeros((0, dim), np.float32)
        ),
        image_size,
    )

"""Refine parent/child keypoints with a top-down pose model (ViTPose)."""

from __future__ import annotations

import argparse
import inspect
import json
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from video_inference.frames import read_frame_image_map
from video_inference.offline_assoc import keypoint_similarity

DEFAULT_REFINER = "usyd-community/vitpose-plus-large"
Refiner = Callable[[list[tuple[int, np.ndarray]]], list[list[np.ndarray]]]

_IN_W, _IN_H = 192, 256
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_NORM_CACHE: dict[str, tuple[Any, Any]] = {}


def fuse_person_keypoints(
    student: np.ndarray,
    refined: np.ndarray,
    box_height: float,
    min_similarity: float = 0.5,
    min_refined_score: float = 0.3,
    box_width: float | None = None,
) -> tuple[np.ndarray, bool]:
    """Combine YOLO and ViTPose keypoints when OKS agrees; promote recovered confs."""
    bh = max(float(box_height), 1.0)
    scale = (
        float(np.sqrt(max(float(box_width), 1.0) * bh))
        if box_width is not None
        else 0.7 * bh
    )
    sim = keypoint_similarity(student, refined, scale=scale)
    if np.isnan(sim) or sim < min_similarity:
        return student.copy(), False
    fused = student.copy()
    take = refined[:, 2] >= min_refined_score
    fused[take, :2] = refined[take, :2]
    rec = take & (student[:, 2] < min_refined_score)
    fused[rec, 2] = np.clip(refined[rec, 2], 0.0, 1.0)
    return fused, True


def _valid_17_kpt_starts(pose: pd.DataFrame) -> dict[tuple[int, int], int]:
    f_arr = pose["frame_idx"].to_numpy()
    t_arr = pose["track_id"].to_numpy()
    k_arr = pose["_k"].to_numpy()
    expected = np.arange(17, dtype=float)
    starts: dict[tuple[int, int], int] = {}
    i, n = 0, len(pose)
    while i < n:
        fv, tv = int(f_arr[i]), int(t_arr[i])
        j = i + 1
        while j < n and int(f_arr[j]) == fv and int(t_arr[j]) == tv:
            j += 1
        if j - i == 17 and np.array_equal(k_arr[i:j], expected):
            starts[(fv, tv)] = i
        i = j
    return starts


def refine_pose_table(
    tracks: pd.DataFrame, pose: pd.DataFrame, refiner: Refiner, batch_frames: int = 32
) -> tuple[pd.DataFrame, dict]:
    """Refine every valid 17-keypoint person-frame in ``pose`` using ``refiner``."""
    pose = pose.copy()
    pose["_k"] = pose["keypoint_name"].map({f"kp_{k:03d}": k for k in range(17)})
    pose = pose.sort_values(["frame_idx", "track_id", "_k"]).reset_index(drop=True)
    xy = pose[["x_m", "y_m", "keypoint_confidence"]].to_numpy(dtype=float, copy=True)
    starts = _valid_17_kpt_starts(pose)

    box_cols = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    per_frame = [
        (int(fi), ft["track_id"].to_numpy(int), ft[box_cols].to_numpy(float))
        for fi, ft in tracks.groupby("frame_idx", sort=True)
    ]
    step = max(1, batch_frames)
    batches = [per_frame[b : b + step] for b in range(0, len(per_frame), step)]
    prefetch_fn = getattr(refiner, "prefetch", None)
    run_pf = getattr(refiner, "run_prefetched", None)
    pf = (
        prefetch_fn([(f, bx) for f, _, bx in batches[0]])
        if prefetch_fn and batches
        else None
    )

    refined_count = person_count = 0
    for idx, batch in enumerate(batches):
        if pf is not None and run_pf is not None:
            nxt = (
                prefetch_fn([(f, bx) for f, _, bx in batches[idx + 1]])
                if idx + 1 < len(batches)
                else None
            )
            results = run_pf(pf)
            pf = nxt
        else:
            results = refiner([(f, bx) for f, _, bx in batch])
        for (fi, tids, boxes), refs in zip(batch, results):
            for tid, box, ref in zip(tids, boxes, refs):
                if (start := starts.get((fi, int(tid)))) is None:
                    continue
                person_count += 1
                fused, used = fuse_person_keypoints(
                    xy[start : start + 17],
                    ref,
                    box_height=float(box[3] - box[1]),
                    box_width=float(box[2] - box[0]),
                )
                if used:
                    xy[start : start + 17] = fused
                    refined_count += 1

    pose[["x_m", "y_m", "keypoint_confidence"]] = xy
    pose = pose.drop(columns="_k")
    share = refined_count / person_count if person_count else 0.0
    return pose, {
        "persons": person_count,
        "persons_refined": refined_count,
        "share_refined": share,
    }


def _center_scale(boxes_xyxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(boxes_xyxy, np.float64).reshape(-1, 4)
    w, h = np.maximum(b[:, 2] - b[:, 0], 1.0), np.maximum(b[:, 3] - b[:, 1], 1.0)
    center = np.stack([0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])], axis=1)
    aspect = _IN_W / _IN_H
    h = np.where(w > aspect * h, w / aspect, h)
    w = np.where(w < aspect * h, h * aspect, w)
    return center.astype(np.float32), (np.stack([w, h], axis=1) / 200.0 * 1.25).astype(
        np.float32
    )


def crop_people(image_rgb: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
    """Affine-crop each person box to a 192x256 RGB patch (uint8, NHWC)."""
    import cv2

    centers, scales = _center_scale(boxes_xyxy)
    crops = np.zeros((len(centers), _IN_H, _IN_W, 3), dtype=np.uint8)
    for i, (c, s) in enumerate(zip(centers, scales)):
        rw, rh = np.maximum(s * 200.0, 1.0)
        sx, sy = (_IN_W - 1.0) / rw, (_IN_H - 1.0) / rh
        mat = np.array(
            [[sx, 0.0, sx * (-c[0] + 0.5 * rw)], [0.0, sy, sy * (-c[1] + 0.5 * rh)]],
            np.float32,
        )
        crops[i] = cv2.warpAffine(
            image_rgb, mat, (_IN_W, _IN_H), flags=cv2.INTER_LINEAR
        )
    return crops


def normalize_crops(crops_nhwc: Any, device: str, dtype: Any) -> Any:
    """uint8 NHWC crops -> ImageNet-normalized NCHW tensor on ``device`` (cached stats)."""
    import torch

    if (cached := _NORM_CACHE.get(str(device))) is None:
        cached = (
            torch.tensor(_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1),
            torch.tensor(_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1),
        )
        _NORM_CACHE[str(device)] = cached
    mean, std = cached
    x = (
        crops_nhwc.to(device=device, non_blocking=True).permute(0, 3, 1, 2).float()
        / 255.0
    )
    return ((x - mean) / std).to(dtype)


def _gaussian_blur_like_scipy(
    heatmaps: Any, sigma: float = 0.8, radius: int = 5
) -> Any:
    import torch
    from torch.nn import functional as nn_f

    off = torch.arange(
        -radius, radius + 1, device=heatmaps.device, dtype=heatmaps.dtype
    )
    k = torch.exp(-0.5 * (off / sigma) ** 2)
    k = k / k.sum()
    n, nk, h, w = heatmaps.shape
    x = heatmaps.reshape(n * nk, 1, h, w)
    x = torch.cat([x[..., :radius].flip(-1), x, x[..., -radius:].flip(-1)], -1)
    x = nn_f.conv2d(x, k.view(1, 1, 1, -1))
    x = torch.cat([x[..., :radius, :].flip(-2), x, x[..., -radius:, :].flip(-2)], -2)
    x = nn_f.conv2d(x, k.view(1, 1, -1, 1))
    return x.reshape(n, nk, h, w)


def decode_heatmaps(heatmaps: Any, boxes_xyxy: np.ndarray) -> np.ndarray:
    """Heatmaps (N, 17, 64, 48) -> image keypoints (N, 17, 3) with guarded DARK refinement."""
    import torch
    from torch.nn import functional as nn_f

    heat = heatmaps.float()
    n, nk, h, w = heat.shape
    scores, idx = heat.reshape(n, nk, -1).max(dim=-1)
    x, y = (idx % w).float(), torch.div(idx, w, rounding_mode="floor").float()
    log_h = torch.log(_gaussian_blur_like_scipy(heat).clamp(0.001, 50.0))
    pad = nn_f.pad(
        log_h.reshape(n * nk, 1, h, w), (1, 1, 1, 1), mode="replicate"
    ).reshape(n, nk, -1)
    px, py = x.long() + 1, y.long() + 1

    def at(dx: int, dy: int) -> Any:
        return pad.gather(-1, ((py + dy) * (w + 2) + (px + dx)).unsqueeze(-1)).squeeze(
            -1
        )

    c = at(0, 0)
    gx, gy = 0.5 * (at(1, 0) - at(-1, 0)), 0.5 * (at(0, 1) - at(0, -1))
    hxx, hyy = at(1, 0) - 2 * c + at(-1, 0), at(0, 1) - 2 * c + at(0, -1)
    hxy = 0.5 * (
        at(1, 1) - at(1, 0) - at(0, 1) + 2 * c - at(-1, 0) - at(0, -1) + at(-1, -1)
    )
    eps = float(np.finfo(np.float32).eps)
    hx, hy = hxx + eps, hyy + eps
    det = hx * hy - hxy * hxy
    valid = det.abs() > 1e-12
    sdet = torch.where(valid, det, torch.ones_like(det))
    sx = torch.where(valid, -(hy * gx - hxy * gy) / sdet, torch.zeros_like(gx)).clamp(
        -1.0, 1.0
    )
    sy = torch.where(valid, -(-hxy * gx + hx * gy) / sdet, torch.zeros_like(gy)).clamp(
        -1.0, 1.0
    )
    x, y = x + sx, y + sy

    centers, scales = _center_scale(boxes_xyxy)
    ct = torch.from_numpy(centers).to(heat.device)
    roi = torch.from_numpy(scales * 200.0).to(heat.device)
    img_x = x * (roi[:, :1] / (w - 1.0)) + ct[:, :1] - roi[:, :1] * 0.5
    img_y = y * (roi[:, 1:] / (h - 1.0)) + ct[:, 1:] - roi[:, 1:] * 0.5
    return torch.stack([img_x, img_y, scores], dim=-1).cpu().numpy()


class ViTPoseRefiner:
    """Context-managed ViTPose refiner with 1-batch async CPU crop prefetch."""

    def __init__(
        self, frames_dir: Path, model_id: str = DEFAULT_REFINER, device: str = "cuda:0"
    ) -> None:
        import torch
        from transformers import VitPoseForPoseEstimation

        self._image_map = read_frame_image_map(frames_dir)
        self._device = device
        self._dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self._model = (
            VitPoseForPoseEstimation.from_pretrained(model_id)
            .to(device)
            .eval()
            .to(self._dtype)
        )
        self._needs_ds = (
            "dataset_index" in inspect.signature(self._model.forward).parameters
        )
        self._io_pool = ThreadPoolExecutor(max_workers=8)
        self._prep_pool = ThreadPoolExecutor(max_workers=1)

    def _read_rgb(self, fidx: int) -> np.ndarray:
        import cv2

        path = self._image_map[fidx]
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Could not read frame image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _prepare(self, batch: list[tuple[int, np.ndarray]]) -> tuple:
        nb = [(f, np.asarray(b, float).reshape(-1, 4)) for f, b in batch]
        keep = [i for i, (_, b) in enumerate(nb) if len(b)]
        if not keep:
            return nb, keep, None, None
        imgs = list(self._io_pool.map(self._read_rgb, [nb[i][0] for i in keep]))
        crops = np.concatenate([crop_people(im, nb[i][1]) for im, i in zip(imgs, keep)])
        boxes = np.concatenate([nb[i][1] for i in keep])
        return nb, keep, crops, boxes

    def prefetch(self, batch: list[tuple[int, np.ndarray]]) -> Future:
        return self._prep_pool.submit(self._prepare, batch)

    def run_prefetched(self, fut: Future) -> list[list[np.ndarray]]:
        import torch

        nb, keep, crops, boxes = fut.result()
        results: list[list[np.ndarray]] = [[] for _ in nb]
        if crops is None or boxes is None:
            return results
        pixels = normalize_crops(torch.from_numpy(crops), self._device, self._dtype)
        kw = {}
        if self._needs_ds:
            kw["dataset_index"] = torch.zeros(
                len(boxes), dtype=torch.int64, device=self._device
            )
        with torch.inference_mode():
            heatmaps = self._model(pixel_values=pixels, **kw).heatmaps
        kps = decode_heatmaps(heatmaps, boxes)
        start = 0
        for i in keep:
            n = len(nb[i][1])
            results[i] = list(kps[start : start + n])
            start += n
        return results

    def __call__(self, batch: list[tuple[int, np.ndarray]]) -> list[list[np.ndarray]]:
        return self.run_prefetched(self.prefetch(batch))

    def close(self) -> None:
        self._prep_pool.shutdown(wait=True)
        self._io_pool.shutdown(wait=True)

    def __enter__(self) -> ViTPoseRefiner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def make_vitpose_refiner(
    frames_dir: Path, model_id: str = DEFAULT_REFINER, device: str = "cuda:0"
) -> ViTPoseRefiner:
    """Build a context-managed :class:`ViTPoseRefiner` for a camera's extracted frames."""
    return ViTPoseRefiner(frames_dir=frames_dir, model_id=model_id, device=device)


def main(argv: Sequence[str] | None = None) -> None:
    """Refine a camera's parent/child keypoints with ViTPose."""
    from video_inference.device import resolve_device

    p = argparse.ArgumentParser(
        description="Refine parent/child keypoints with ViTPose."
    )
    p.add_argument("--camera-dir", type=Path, required=True)
    p.add_argument("--tracks-input", default="tracks_2d_filtered.csv")
    p.add_argument("--pose-input", default="pose_3d_filtered.csv")
    p.add_argument("--pose-output", default="pose_3d_refined.csv")
    p.add_argument("--summary-output", default="keypoint_refinement_summary.json")
    p.add_argument("--model", default=DEFAULT_REFINER)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    dev = (
        args.device if args.device.startswith("cuda:") else resolve_device(args.device)
    )
    dev = "cuda:0" if dev == "cuda" else dev
    tracks = pd.read_csv(args.camera_dir / args.tracks_input)
    pose = pd.read_csv(args.camera_dir / args.pose_input)
    with make_vitpose_refiner(args.camera_dir / "frames", args.model, dev) as refiner:
        refined, summary = refine_pose_table(tracks, pose, refiner)
    refined.to_csv(args.camera_dir / args.pose_output, index=False)
    summary["model"] = args.model
    (args.camera_dir / args.summary_output).write_text(
        json.dumps(summary, indent=2), "utf-8"
    )
    print(
        f"[refine] {args.camera_dir.name}: {summary['share_refined']:.0%} of {summary['persons']} refined."
    )


if __name__ == "__main__":
    main()

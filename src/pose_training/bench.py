"""Benchmark harness for the portal's two-person pose + tracking pipeline.

The harness separates the expensive part (running the pose model) from the cheap
part (tracking / identity association), so tracking variants can be compared in
seconds on every portal session:

1. ``cache``  -- run the pose model once per camera at a low confidence threshold
   and store every detection (box, keypoints, ReID embedding) in an ``.npz``.
2. ``eval``   -- run named association variants from the cache and score them.

Scores:

- ``two_person_rate``: share of frames where both parent and child are output.
- ``role_acc`` / ``recall``: agreement with the colleague's anchor labels
  (``anchors.json`` written by the portal annotation page). These are the only
  human identity labels available. Variants receive the *fit* half of the
  anchors and are scored on the held-out *test* half.
- ``role_flips_per_min``: how often parent and child boxes swap between
  consecutive frames (a proxy for identity switches).

Example:
    uv run python -m pose_training.bench cache
    uv run python -m pose_training.bench eval --variants deployed botsort_fixed
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from video_inference.detection_cache import DetCache, build_detection_cache
from video_inference.paths import MODELS_DIR, OUTPUT_DIR, TRAINING_DATA_DIR

OUTPUT_ROOT = OUTPUT_DIR
# The portal deletes its job folders on every start, so the colleague's anchor
# labels (the benchmark's ground truth) are read from a backup when present.
_JOB_BACKUP = TRAINING_DATA_DIR / "portal_backup_261009" / "portal_jobs"
JOB_ROOT = _JOB_BACKUP if _JOB_BACKUP.exists() else OUTPUT_ROOT / "portal_jobs"
DEFAULT_CACHE_DIR = TRAINING_DATA_DIR / "bench_cache"
DEFAULT_MODEL = MODELS_DIR / "yolo11l-pose-dense.pt"

Box = tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# Anchor ground truth
# ---------------------------------------------------------------------------


@dataclass
class AnchorGold:
    """One human-labeled anchor frame with parent and child boxes."""

    timestamp_s: float
    parent_box: Box
    child_box: Box


def load_anchor_gold(job_dir: Path, camera_id: str) -> list[AnchorGold]:
    """Load the colleague's parent/child anchor labels for one camera.

    Args:
        job_dir: Portal job directory containing ``anchors/<camera_id>/``.
        camera_id: ``camera_a`` or ``camera_b``.

    Returns:
        Non-skipped anchors with parent and child boxes, in file order.
    """
    cam_dir = job_dir / "anchors" / camera_id
    labels_path = cam_dir / "anchors.json"
    manifest_path = cam_dir / "manifest.json"
    if not labels_path.exists() or not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_frame = {int(m["frame_idx"]): m for m in manifest}
    gold: list[AnchorGold] = []
    for entry in json.loads(labels_path.read_text(encoding="utf-8")):
        if entry.get("skipped"):
            continue
        meta = by_frame.get(int(entry["frame_idx"]))
        if meta is None:
            continue
        boxes = {int(t["track_id"]): tuple(t["bbox_xyxy"]) for t in meta["tracks"]}
        parent = boxes.get(int(entry["parent_track_id"]))
        child = boxes.get(int(entry["child_track_id"]))
        if parent is None or child is None:
            continue
        gold.append(AnchorGold(float(meta["timestamp_s"]), parent, child))
    return gold


def split_anchors(
    gold: Sequence[AnchorGold],
) -> tuple[list[AnchorGold], list[AnchorGold]]:
    """Split anchors into fit/test halves, alternating in time order.

    Returns:
        ``(fit, test)``: anchors at even and odd time ranks.
    """
    ordered = sorted(gold, key=lambda g: g.timestamp_s)
    return ordered[0::2], ordered[1::2]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _role_boxes(assign: pd.DataFrame) -> dict[int, dict[str, Box]]:
    out: dict[int, dict[str, Box]] = {}
    for row in assign.itertuples(index=False):
        out.setdefault(int(row.frame_idx), {})[str(row.role)] = (
            float(row.x1),
            float(row.y1),
            float(row.x2),
            float(row.y2),
        )
    return out


def two_person_rate(assign: pd.DataFrame, n_frames: int) -> float:
    """Share of frames where both a parent and a child box are output."""
    if n_frames <= 0 or assign.empty:
        return 0.0
    roles = assign.groupby("frame_idx")["role"].nunique()
    return float((roles >= 2).sum() / n_frames)


def anchor_scores(
    assign: pd.DataFrame,
    gold: Sequence[AnchorGold],
    iou_thresh: float = 0.5,
    time_tol_s: float = 0.05,
) -> dict[str, float]:
    """Score role accuracy and recall against anchor labels.

    Each anchor contributes two gold people (parent and child).

    Args:
        assign: Variant output with frame_idx, timestamp_s, role, x1..y2.
        gold: Anchor labels to score against.
        iou_thresh: IoU needed for an output box to match a gold box.
        time_tol_s: Max timestamp difference to match an anchor frame.

    Returns:
        ``n_anchors``, ``role_acc`` (gold people matched by a box with the
        correct role) and ``recall`` (gold people matched by any output box).
    """
    if not gold:
        return {"n_anchors": 0, "role_acc": float("nan"), "recall": float("nan")}
    times = assign.drop_duplicates("frame_idx")[["frame_idx", "timestamp_s"]]
    t_arr = times["timestamp_s"].to_numpy(dtype=float)
    f_arr = times["frame_idx"].to_numpy()
    boxes = _role_boxes(assign)
    correct = covered = 0
    for g in gold:
        frame_boxes: dict[str, Box] = {}
        if len(t_arr):
            k = int(np.argmin(np.abs(t_arr - g.timestamp_s)))
            if abs(t_arr[k] - g.timestamp_s) <= time_tol_s:
                frame_boxes = boxes.get(int(f_arr[k]), {})
        for role, gbox in (("parent", g.parent_box), ("child", g.child_box)):
            if role in frame_boxes and box_iou(frame_boxes[role], gbox) >= iou_thresh:
                correct += 1
            if any(box_iou(b, gbox) >= iou_thresh for b in frame_boxes.values()):
                covered += 1
    n = 2 * len(gold)
    return {"n_anchors": len(gold), "role_acc": correct / n, "recall": covered / n}


def child_taller_rate(assign: pd.DataFrame, ratio: float = 1.15) -> float:
    """Share of two-person frames where the child's box is clearly taller.

    Parents are usually larger than children in this footage, so a high rate
    over a stretch of frames points to swapped roles (it is not zero even
    when correct: a seated parent next to a standing child).
    """
    if assign.empty:
        return float("nan")
    h = assign.assign(h=assign["y2"] - assign["y1"]).pivot_table(
        index="frame_idx", columns="role", values="h", aggfunc="first"
    )
    if not {"parent", "child"} <= set(h.columns):
        return float("nan")
    both = h.dropna(subset=["parent", "child"])
    if both.empty:
        return float("nan")
    return float((both["child"] > ratio * both["parent"]).mean())


def kept_confident_rate(
    assign: pd.DataFrame,
    reference: pd.DataFrame,
    min_conf: float = 0.5,
    iou: float = 0.5,
) -> float:
    """Share of confident reference detections that the variant still outputs.

    Args:
        assign: Variant output (x1..y2 per role).
        reference: Deployed ``tracks_2d.csv`` (bbox_* and track_confidence).
        min_conf: Only reference boxes at or above this confidence count.
        iou: IoU needed for an output box to cover a reference box.

    Returns:
        Fraction of confident reference boxes covered by any output box.
    """
    ref = reference[reference["track_confidence"] >= min_conf]
    if ref.empty:
        return float("nan")
    out_boxes: dict[int, list[Box]] = {}
    for r in assign.itertuples(index=False):
        out_boxes.setdefault(int(r.frame_idx), []).append((r.x1, r.y1, r.x2, r.y2))
    covered = 0
    for r in ref.itertuples(index=False):
        box = (r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2)
        if any(box_iou(box, b) >= iou for b in out_boxes.get(int(r.frame_idx), [])):
            covered += 1
    return covered / len(ref)


def role_flips_per_min(
    assign: pd.DataFrame, margin: float = 0.2, max_gap_s: float = 1.0
) -> float:
    """Rate of parent/child box swaps between nearby two-person frames.

    A swap is counted when the cross-role IoU sum beats the same-role IoU sum
    by ``margin``. Pairs separated by more than ``max_gap_s`` (such as
    inter-block gaps between Grocery and Storybook) are skipped so they neither
    inflate covered duration nor trigger spurious cross-block flips.

    Args:
        assign: Variant output with frame_idx, timestamp_s, role, x1..y2.
        margin: Minimum cross-role over same-role IoU advantage to count a flip.
        max_gap_s: Maximum timestamp delta (seconds) between compared frames.

    Returns:
        Swaps per minute of footage covered by adjacent two-person frames.
    """
    boxes = _role_boxes(assign)
    times = assign.drop_duplicates("frame_idx").set_index("frame_idx")["timestamp_s"]
    frames = sorted(f for f, b in boxes.items() if len(b) >= 2)
    flips = 0
    covered_s = 0.0
    for prev, cur in zip(frames, frames[1:]):
        dt = float(times[cur] - times[prev])
        if dt <= 0.0 or dt > max_gap_s:
            continue
        p0, c0 = boxes[prev]["parent"], boxes[prev]["child"]
        p1, c1 = boxes[cur]["parent"], boxes[cur]["child"]
        same = box_iou(p1, p0) + box_iou(c1, c0)
        cross = box_iou(p1, c0) + box_iou(c1, p0)
        if cross > same + margin:
            flips += 1
        covered_s += dt
    return flips / (covered_s / 60.0) if covered_s > 0 else 0.0


# ---------------------------------------------------------------------------
# Analysis blocks & extra-person masking
# ---------------------------------------------------------------------------


def _parse_windows(items: Any) -> list[tuple[float, float]]:
    """Extract valid ``(start_s, end_s)`` intervals from metadata dicts."""
    out: list[tuple[float, float]] = []
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        start = item.get("start_s")
        end = item.get("end_s")
        if start is None or end is None:
            continue
        start_f, end_f = float(start), float(end)
        if end_f > start_f:
            out.append((start_f, end_f))
    return out


def load_camera_time_windows(
    job_dir: Path, camera_id: str
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Load per-camera analysis blocks and extra-person windows from metadata.

    Reads ``submission_metadata.json`` in ``job_dir`` when present, preferring
    per-camera maps (``analysis_blocks_by_camera`` /
    ``extra_person_windows_by_camera``) over top-level lists.

    Returns:
        ``(analysis_blocks, extra_person_windows)`` as lists of
        ``(start_s, end_s)`` tuples.
    """
    meta_path = job_dir / "submission_metadata.json"
    if not meta_path.exists():
        return [], []
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    blocks_by_cam = meta.get("analysis_blocks_by_camera")
    if isinstance(blocks_by_cam, dict) and camera_id in blocks_by_cam:
        blocks = _parse_windows(blocks_by_cam[camera_id])
    else:
        blocks = _parse_windows(meta.get("analysis_blocks") or meta.get("blocks"))

    excl_by_cam = meta.get("extra_person_windows_by_camera")
    if isinstance(excl_by_cam, dict) and camera_id in excl_by_cam:
        exclusions = _parse_windows(excl_by_cam[camera_id])
    else:
        exclusions = _parse_windows(meta.get("extra_person_windows"))

    return blocks, exclusions


def valid_timestamp_mask(
    timestamps: Sequence[float] | np.ndarray,
    analysis_blocks: Sequence[tuple[float, float]] = (),
    extra_person_windows: Sequence[tuple[float, float]] = (),
) -> np.ndarray:
    """Return a boolean mask keeping in-block, non-excluded timestamps."""
    ts = np.asarray(timestamps, dtype=float)
    if ts.size == 0:
        return np.zeros((0,), dtype=bool)
    if analysis_blocks:
        keep = np.zeros(ts.shape, dtype=bool)
        for start_s, end_s in analysis_blocks:
            keep |= (ts >= start_s) & (ts <= end_s)
    else:
        keep = np.ones(ts.shape, dtype=bool)
    for start_s, end_s in extra_person_windows:
        keep &= ~((ts >= start_s) & (ts <= end_s))
    return keep


def filter_det_cache(cache: DetCache, keep_mask: np.ndarray) -> DetCache:
    """Return a DetCache restricted to frames where ``keep_mask`` is True."""
    keep_mask = np.asarray(keep_mask, dtype=bool)
    if keep_mask.size == cache.n_frames and keep_mask.all():
        return cache
    kept_indices = np.flatnonzero(keep_mask)
    det_slices = [cache.frame_dets(int(i)) for i in kept_indices]
    det_indices = (
        np.concatenate(
            [np.arange(sl.start, sl.stop, dtype=np.int64) for sl in det_slices]
        )
        if det_slices
        else np.zeros((0,), dtype=np.int64)
    )
    lengths = np.array([sl.stop - sl.start for sl in det_slices], dtype=np.int64)
    offsets = np.zeros(len(kept_indices) + 1, dtype=np.int64)
    if len(lengths):
        np.cumsum(lengths, out=offsets[1:])
    return DetCache(
        frame_idx=cache.frame_idx[kept_indices],
        timestamp_s=cache.timestamp_s[kept_indices],
        offsets=offsets,
        boxes=cache.boxes[det_indices],
        conf=cache.conf[det_indices],
        keypoints=cache.keypoints[det_indices],
        embeddings=cache.embeddings[det_indices],
        image_size=cache.image_size,
    )


# ---------------------------------------------------------------------------
# Session discovery
# ---------------------------------------------------------------------------


@dataclass
class BenchCamera:
    """One camera of one portal session available for benchmarking."""

    session_id: str
    camera_id: str
    camera_dir: Path
    job_dir: Path

    @property
    def key(self) -> str:
        """Stable identifier, e.g. ``P003_camera_a``."""
        return f"{self.session_id}_{self.camera_id}"


def discover_cameras(job_root: Path = JOB_ROOT) -> list[BenchCamera]:
    """List cameras whose frames and anchor labels are on disk.

    Uses the most recent job per session, since reruns overwrite the session's
    output directory.
    """
    latest: dict[str, Path] = {}
    for job_dir in sorted(job_root.glob("2*")):
        meta_path = job_dir / "submission_metadata.json"
        if not meta_path.exists():
            continue
        session_id = json.loads(meta_path.read_text(encoding="utf-8"))["session_id"]
        latest[session_id] = job_dir  # sorted by timestamp prefix, last wins
    cameras: list[BenchCamera] = []
    for session_id, job_dir in sorted(latest.items()):
        for cam in ("camera_a", "camera_b"):
            # Superseded sessions are moved to output/_archive; look there too.
            camera_dir = next(
                (
                    root / session_id / cam
                    for root in (OUTPUT_ROOT, OUTPUT_ROOT / "_archive")
                    if (root / session_id / cam / "frames" / "frame_index.csv").exists()
                ),
                OUTPUT_ROOT / session_id / cam,
            )
            if (camera_dir / "frames" / "frame_index.csv").exists() and (
                job_dir / "anchors" / cam / "anchors.json"
            ).exists():
                cameras.append(BenchCamera(session_id, cam, camera_dir, job_dir))
    return cameras


# ---------------------------------------------------------------------------
# Cache building
# ---------------------------------------------------------------------------


def build_cache(
    camera_dir: Path,
    model_path: Path = DEFAULT_MODEL,
    conf: float = 0.05,
    imgsz: int = 960,
    batch_size: int = 32,
    device: str = "cuda:0",
) -> DetCache:
    """Run the pose model on every extracted frame of a portal camera directory.

    Args:
        camera_dir: Portal camera output directory with ``frames/``.
        model_path: Ultralytics pose weights.
        conf: Detection threshold (keep low; variants filter later).
        imgsz: Inference size.
        batch_size: Frames per model call.
        device: Torch device.

    Returns:
        The populated detection cache.
    """
    index = pd.read_csv(camera_dir / "frames" / "frame_index.csv")
    return build_detection_cache(
        image_paths=[camera_dir / "frames" / name for name in index["image_name"]],
        frame_idx=index["frame_idx"].to_numpy(),
        timestamp_s=index["timestamp_s"].to_numpy(dtype=float),
        model_path=model_path,
        conf=conf,
        imgsz=imgsz,
        batch_size=batch_size,
        device=device,
    )


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------

VariantFn = Callable[[DetCache, Sequence[AnchorGold]], pd.DataFrame]
VARIANTS: dict[str, VariantFn] = {}


def register(name: str) -> Callable[[VariantFn], VariantFn]:
    """Register an association variant under ``name``."""

    def deco(fn: VariantFn) -> VariantFn:
        VARIANTS[name] = fn
        return fn

    return deco


def _filter_df_windows(
    df: pd.DataFrame,
    analysis_blocks: Sequence[tuple[float, float]],
    extra_person_windows: Sequence[tuple[float, float]],
) -> pd.DataFrame:
    """Filter a DataFrame with a ``timestamp_s`` column by blocks/exclusions."""
    if df.empty or "timestamp_s" not in df.columns:
        return df
    if not analysis_blocks and not extra_person_windows:
        return df
    mask = valid_timestamp_mask(
        df["timestamp_s"].to_numpy(dtype=float),
        analysis_blocks,
        extra_person_windows,
    )
    return df.loc[mask].reset_index(drop=True)


def evaluate_camera(
    camera: BenchCamera,
    variant: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    cache: DetCache | None = None,
    gold: Sequence[AnchorGold] | None = None,
    reference_tracks: pd.DataFrame | None = None,
    analysis_blocks: Sequence[tuple[float, float]] | None = None,
    extra_person_windows: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Run one variant on one camera and return its scores."""
    if analysis_blocks is None or extra_person_windows is None:
        loaded_blocks, loaded_excl = load_camera_time_windows(
            camera.job_dir, camera.camera_id
        )
        if analysis_blocks is None:
            analysis_blocks = loaded_blocks
        if extra_person_windows is None:
            extra_person_windows = loaded_excl

    all_gold = (
        list(gold)
        if gold is not None
        else load_anchor_gold(camera.job_dir, camera.camera_id)
    )
    if all_gold and (analysis_blocks or extra_person_windows):
        gold_mask = valid_timestamp_mask(
            [g.timestamp_s for g in all_gold], analysis_blocks, extra_person_windows
        )
        all_gold = [g for g, keep in zip(all_gold, gold_mask) if keep]
    fit, test = split_anchors(all_gold)

    if variant == "deployed":
        assign = deployed_assignment(camera, fit)
        assign = _filter_df_windows(assign, analysis_blocks, extra_person_windows)
        frame_index = pd.read_csv(camera.camera_dir / "frames" / "frame_index.csv")
        frame_index = _filter_df_windows(
            frame_index, analysis_blocks, extra_person_windows
        )
        n_frames = len(frame_index)
    else:
        cam_cache = (
            cache
            if cache is not None
            else DetCache.load(cache_dir / f"{camera.key}.npz")
        )
        if analysis_blocks or extra_person_windows:
            mask = valid_timestamp_mask(
                cam_cache.timestamp_s, analysis_blocks, extra_person_windows
            )
            cam_cache = filter_det_cache(cam_cache, mask)
        # Look up through the importable module: when run as __main__, variants
        # register on ``pose_training.bench``, not on this module object.
        import pose_training.bench as registry

        assign = registry.VARIANTS[variant](cam_cache, fit)
        assign = _filter_df_windows(assign, analysis_blocks, extra_person_windows)
        n_frames = cam_cache.n_frames

    if reference_tracks is None:
        tracks_path = camera.camera_dir / "tracks_2d.csv"
        ref = pd.read_csv(tracks_path) if tracks_path.exists() else None
    else:
        ref = reference_tracks
    if ref is not None:
        ref = _filter_df_windows(ref, analysis_blocks, extra_person_windows)
        kept_conf = kept_confident_rate(assign, ref)
    else:
        kept_conf = float("nan")

    scores = anchor_scores(assign, test)
    return {
        "camera": camera.key,
        "variant": variant,
        "two_person_rate": two_person_rate(assign, n_frames),
        "role_acc": scores["role_acc"],
        "recall": scores["recall"],
        "n_test_anchors": scores["n_anchors"],
        "role_flips_per_min": role_flips_per_min(assign),
        "child_taller_rate": child_taller_rate(assign),
        "kept_confident": kept_conf,
    }


def evaluate_cameras(
    cameras: Sequence[BenchCamera],
    variants: Sequence[str],
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Evaluate variants across cameras using a camera-outer loop.

    Each camera's ``.npz`` detection cache, anchor ground truth, metadata time
    windows, and reference tracks are loaded once and reused across every
    variant, avoiding repeated disk reads and decompression.
    """
    needs_cache = any(v != "deployed" for v in variants)
    rows: list[dict[str, Any]] = []
    for camera in cameras:
        blocks, exclusions = load_camera_time_windows(camera.job_dir, camera.camera_id)
        gold = load_anchor_gold(camera.job_dir, camera.camera_id)
        tracks_path = camera.camera_dir / "tracks_2d.csv"
        ref_tracks = pd.read_csv(tracks_path) if tracks_path.exists() else None
        cam_cache: DetCache | None = None
        if needs_cache:
            raw_cache = DetCache.load(cache_dir / f"{camera.key}.npz")
            if blocks or exclusions:
                mask = valid_timestamp_mask(raw_cache.timestamp_s, blocks, exclusions)
                cam_cache = filter_det_cache(raw_cache, mask)
            else:
                cam_cache = raw_cache
        for variant in variants:
            rows.append(
                evaluate_camera(
                    camera,
                    variant,
                    cache_dir,
                    cache=cam_cache,
                    gold=gold,
                    reference_tracks=ref_tracks,
                    analysis_blocks=blocks,
                    extra_person_windows=exclusions,
                )
            )
    return rows


def deployed_assignment(camera: BenchCamera, fit: Sequence[AnchorGold]) -> pd.DataFrame:
    """Re-run the deployed role assignment on the deployed raw tracks.

    Uses ``video_analysis.track_filter`` with only the *fit* anchors, so the
    held-out anchors stay unseen, exactly like the variants.
    """
    from pose_training.assoc_variants import anchors_to_filter_json, run_track_filter

    tracks = pd.read_csv(camera.camera_dir / "tracks_2d.csv")
    anchors = anchors_to_filter_json(tracks, fit)
    return run_track_filter(camera, anchors)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_cache = sub.add_parser("cache", help="Build detection caches.")
    p_cache.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_cache.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p_cache.add_argument("--only", nargs="*", default=None)
    p_eval = sub.add_parser("eval", help="Score association variants.")
    p_eval.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_eval.add_argument("--variants", nargs="+", required=True)
    p_eval.add_argument("--only", nargs="*", default=None)
    p_eval.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    cameras = discover_cameras()
    if args.only:
        cameras = [c for c in cameras if c.key in set(args.only)]

    if args.cmd == "cache":
        for cam in cameras:
            out = args.cache_dir / f"{cam.key}.npz"
            if out.exists():
                print(f"[bench] cached already: {cam.key}")
                continue
            cache = build_cache(cam.camera_dir, model_path=args.model)
            cache.save(out)
            print(f"[bench] {cam.key}: {cache.n_frames} frames, {len(cache.conf)} dets")
        return

    import pose_training.assoc_variants  # noqa: F401  (registers variants)

    rows = evaluate_cameras(cameras, args.variants, args.cache_dir)
    df = pd.DataFrame(rows)
    if args.out:
        df.to_csv(args.out, index=False)
    summary = df.groupby("variant")[
        [
            "two_person_rate",
            "role_acc",
            "recall",
            "role_flips_per_min",
            "child_taller_rate",
            "kept_confident",
        ]
    ].mean()
    print(df.to_string(index=False))
    print("\nMEAN over cameras")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()

"""Benchmark harness for the portal's two-person pose + tracking pipeline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pose_training.boxes import box_iou
from video_inference.detection_cache import DetCache, build_detection_cache
from video_inference.paths import MODELS_DIR, OUTPUT_DIR, TRAINING_DATA_DIR

OUTPUT_ROOT = OUTPUT_DIR
_JOB_BACKUP = TRAINING_DATA_DIR / "portal_backup_261009" / "portal_jobs"
JOB_ROOT = _JOB_BACKUP if _JOB_BACKUP.exists() else OUTPUT_ROOT / "portal_jobs"
DEFAULT_CACHE_DIR = TRAINING_DATA_DIR / "bench_cache"
DEFAULT_MODEL = MODELS_DIR / "yolo11l-pose-dense.pt"

Box = tuple[float, float, float, float]


@dataclass
class AnchorGold:
    """One human-labeled anchor frame with parent and child boxes."""

    timestamp_s: float
    parent_box: Box
    child_box: Box


def load_anchor_gold(job_dir: Path, camera_id: str) -> list[AnchorGold]:
    """Load non-skipped parent/child anchor labels for one camera."""
    cdir = job_dir / "anchors" / camera_id
    lp, mp = cdir / "anchors.json", cdir / "manifest.json"
    if not lp.exists() or not mp.exists():
        return []
    by_f = {int(m["frame_idx"]): m for m in json.loads(mp.read_text(encoding="utf-8"))}
    gold: list[AnchorGold] = []
    for e in json.loads(lp.read_text(encoding="utf-8")):
        if e.get("skipped"):
            continue
        meta = by_f.get(int(e["frame_idx"]))
        if meta is None:
            continue
        bmap = {int(t["track_id"]): tuple(t["bbox_xyxy"]) for t in meta["tracks"]}
        p, c = bmap.get(int(e["parent_track_id"])), bmap.get(int(e["child_track_id"]))
        if p is not None and c is not None:
            gold.append(AnchorGold(float(meta["timestamp_s"]), p, c))
    return gold


def split_anchors(
    gold: Sequence[AnchorGold], mode: str = "alternating"
) -> tuple[list[AnchorGold], list[AnchorGold]]:
    """Split anchors into ``(fit, test)`` via alternating, contiguous, or block split."""
    ordered = sorted(gold, key=lambda g: g.timestamp_s)
    if mode == "alternating":
        return ordered[0::2], ordered[1::2]
    if mode == "contiguous":
        mid = max(1, len(ordered) // 2) if ordered else 0
        return ordered[:mid], ordered[mid:]
    if mode == "block":
        if len(ordered) < 2:
            return ordered, []
        gaps = [b.timestamp_s - a.timestamp_s for a, b in zip(ordered, ordered[1:])]
        bi = int(np.argmax(gaps))
        cut = bi + 1 if gaps[bi] > 30.0 else max(1, len(ordered) // 2)
        return ordered[:cut], ordered[cut:]
    raise ValueError(f"Unknown anchor split mode: {mode!r}")


def nearest_frame_idx(
    t_arr: np.ndarray, f_arr: np.ndarray, timestamp_s: float, tol_s: float = 0.05
) -> int | None:
    """Return frame_idx whose timestamp is within ``tol_s`` of ``timestamp_s``."""
    if not len(t_arr):
        return None
    k = int(np.argmin(np.abs(t_arr - timestamp_s)))
    return int(f_arr[k]) if abs(t_arr[k] - timestamp_s) <= tol_s else None


def _role_boxes(assign: pd.DataFrame) -> dict[int, dict[str, Box]]:
    out: dict[int, dict[str, Box]] = {}
    for r in assign.itertuples(index=False):
        box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        out.setdefault(int(r.frame_idx), {})[str(r.role)] = box
    return out


def two_person_rate(assign: pd.DataFrame, n_frames: int) -> float:
    """Share of frames where both a parent and a child box are output."""
    if n_frames <= 0 or assign.empty:
        return 0.0
    return float((assign.groupby("frame_idx")["role"].nunique() >= 2).sum() / n_frames)


def anchor_scores(
    assign: pd.DataFrame,
    gold: Sequence[AnchorGold],
    iou_thresh: float = 0.5,
    time_tol_s: float = 0.05,
) -> dict[str, float]:
    """Score role accuracy and 1-to-1 recall against anchor labels."""
    if not gold:
        return {"n_anchors": 0, "role_acc": float("nan"), "recall": float("nan")}
    if assign.empty:
        return {"n_anchors": len(gold), "role_acc": 0.0, "recall": 0.0}
    times = assign.drop_duplicates("frame_idx")[["frame_idx", "timestamp_s"]]
    t_arr = times["timestamp_s"].to_numpy(dtype=float)
    f_arr = times["frame_idx"].to_numpy()
    boxes = _role_boxes(assign)
    correct = covered = 0
    for g in gold:
        fi = nearest_frame_idx(t_arr, f_arr, g.timestamp_s, time_tol_s)
        fb = boxes.get(fi, {}) if fi is not None else {}
        glist = (("parent", g.parent_box), ("child", g.child_box))
        for role, gb in glist:
            if role in fb and box_iou(fb[role], gb) >= iou_thresh:
                correct += 1
        outs = list(fb.values())
        if outs:
            mat = np.array([[box_iou(ob, gb) for ob in outs] for _, gb in glist], float)
            covered += int(
                sum(
                    mat[r, c] >= iou_thresh
                    for r, c in zip(*linear_sum_assignment(-mat))
                )
            )
    n = 2 * len(gold)
    return {"n_anchors": len(gold), "role_acc": correct / n, "recall": covered / n}


def child_taller_rate(assign: pd.DataFrame, ratio: float = 1.15) -> float:
    """Share of two-person frames where the child box is clearly taller."""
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
    reference: pd.DataFrame | None,
    min_conf: float = 0.5,
    iou: float = 0.5,
) -> float:
    """Share of confident reference detections still covered by any output box."""
    if reference is None or reference.empty:
        return float("nan")
    ref = reference[reference["track_confidence"] >= min_conf]
    if ref.empty:
        return float("nan")
    if assign.empty:
        return 0.0
    ob: dict[int, list[Box]] = {}
    for r in assign.itertuples(index=False):
        ob.setdefault(int(r.frame_idx), []).append((r.x1, r.y1, r.x2, r.y2))
    cov = 0
    for r in ref.itertuples(index=False):
        b = (r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2)
        cov += int(any(box_iou(b, x) >= iou for x in ob.get(int(r.frame_idx), [])))
    return cov / len(ref)


def role_flips_per_min(
    assign: pd.DataFrame, margin: float = 0.2, max_gap_s: float = 1.0
) -> float:
    """Rate of parent/child box swaps across consecutive two-person frames."""
    if assign.empty:
        return 0.0
    boxes = _role_boxes(assign)
    times = assign.drop_duplicates("frame_idx").set_index("frame_idx")["timestamp_s"]
    frames = sorted(f for f, b in boxes.items() if len(b) >= 2)
    flips, cov_s = 0, 0.0
    for prev, cur in zip(frames, frames[1:]):
        dt = float(times[cur] - times[prev])
        if not (0.0 < dt <= max_gap_s):
            continue
        p0, c0 = boxes[prev]["parent"], boxes[prev]["child"]
        p1, c1 = boxes[cur]["parent"], boxes[cur]["child"]
        same = box_iou(p1, p0) + box_iou(c1, c0)
        cross = box_iou(p1, c0) + box_iou(c1, p0)
        if cross > same + margin:
            flips += 1
        cov_s += dt
    return flips / (cov_s / 60.0) if cov_s > 0 else 0.0


@dataclass
class BenchCamera:
    """One camera of one portal session available for benchmarking."""

    session_id: str
    camera_id: str
    camera_dir: Path
    job_dir: Path

    @property
    def key(self) -> str:
        return f"{self.session_id}_{self.camera_id}"


def discover_cameras(job_root: Path = JOB_ROOT) -> list[BenchCamera]:
    """List cameras whose frames and anchor labels exist on disk."""
    latest: dict[str, Path] = {}
    for jdir in sorted(job_root.glob("2*")):
        meta = jdir / "submission_metadata.json"
        if meta.exists():
            latest[json.loads(meta.read_text(encoding="utf-8"))["session_id"]] = jdir
    cams: list[BenchCamera] = []
    roots = (OUTPUT_ROOT, OUTPUT_ROOT / "_archive")
    for sid, jdir in sorted(latest.items()):
        for cam in ("camera_a", "camera_b"):
            cdir = next(
                (
                    r / sid / cam
                    for r in roots
                    if (r / sid / cam / "frames/frame_index.csv").exists()
                ),
                OUTPUT_ROOT / sid / cam,
            )
            if (cdir / "frames/frame_index.csv").exists() and (
                jdir / f"anchors/{cam}/anchors.json"
            ).exists():
                cams.append(BenchCamera(sid, cam, cdir, jdir))
    return cams


def build_cache(
    camera_dir: Path,
    model_path: Path = DEFAULT_MODEL,
    conf: float = 0.05,
    imgsz: int = 960,
    batch_size: int = 32,
    device: str = "cuda:0",
) -> DetCache:
    """Run the pose model on every extracted frame of a portal camera directory."""
    idx = pd.read_csv(camera_dir / "frames/frame_index.csv")
    return build_detection_cache(
        image_paths=[camera_dir / "frames" / n for n in idx["image_name"]],
        frame_idx=idx["frame_idx"].to_numpy(),
        timestamp_s=idx["timestamp_s"].to_numpy(dtype=float),
        model_path=model_path,
        conf=conf,
        imgsz=imgsz,
        batch_size=batch_size,
        device=device,
    )


VariantFn = Callable[[DetCache, Sequence[AnchorGold]], pd.DataFrame]
VARIANTS: dict[str, VariantFn] = {}


def register(name: str) -> Callable[[VariantFn], VariantFn]:
    """Register an association variant under ``name``."""

    def deco(fn: VariantFn) -> VariantFn:
        VARIANTS[name] = fn
        return fn

    return deco


def deployed_assignment(
    camera: BenchCamera, fit: Sequence[AnchorGold], tracks: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Re-run the deployed role assignment on deployed raw tracks using fit anchors."""
    from pose_training.assoc_variants import (
        anchors_to_filter_json,
        nearest_anchor_roles,
    )

    df = (
        tracks
        if tracks is not None
        else pd.read_csv(camera.camera_dir / "tracks_2d.csv")
    )
    return nearest_anchor_roles(df, anchors_to_filter_json(df, fit))


def evaluate_camera(
    camera: BenchCamera,
    variant: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    cache: DetCache | None = None,
    gold: Sequence[AnchorGold] | None = None,
    tracks: pd.DataFrame | None = None,
    split_mode: str = "alternating",
) -> dict[str, Any]:
    """Run one variant on one camera and return its scores."""
    all_g = (
        list(gold)
        if gold is not None
        else load_anchor_gold(camera.job_dir, camera.camera_id)
    )
    fit, test = split_anchors(all_g, mode=split_mode)
    tp = camera.camera_dir / "tracks_2d.csv"
    ref = tracks if tracks is not None else (pd.read_csv(tp) if tp.exists() else None)
    if variant == "deployed":
        assign = deployed_assignment(camera, fit, tracks=ref)
        n_frames = len(pd.read_csv(camera.camera_dir / "frames/frame_index.csv"))
    else:
        c = (
            cache
            if cache is not None
            else DetCache.load(cache_dir / f"{camera.key}.npz")
        )
        import pose_training.bench as registry

        assign, n_frames = registry.VARIANTS[variant](c, fit), c.n_frames
    sc = anchor_scores(assign, test)
    return {
        "camera": camera.key,
        "variant": variant,
        "two_person_rate": two_person_rate(assign, n_frames),
        "role_acc": sc["role_acc"],
        "recall": sc["recall"],
        "n_test_anchors": sc["n_anchors"],
        "role_flips_per_min": role_flips_per_min(assign),
        "child_taller_rate": child_taller_rate(assign),
        "kept_confident": kept_confident_rate(assign, ref),
    }


def _weighted_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "two_person_rate",
        "role_acc",
        "recall",
        "role_flips_per_min",
        "child_taller_rate",
        "kept_confident",
    ]
    summ = df.groupby("variant")[cols].mean()
    for col in ("role_acc", "recall"):
        summ[f"{col}_w"] = df.groupby("variant").apply(
            lambda g: (
                float(np.average(g[col].fillna(0.0), weights=g["n_test_anchors"]))
                if g["n_test_anchors"].sum() > 0
                else float("nan")
            ),
            include_groups=False,
        )
    return summ


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("cache", help="Build detection caches.")
    pc.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    pc.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    pc.add_argument("--only", nargs="*", default=None)
    pe = sub.add_parser("eval", help="Score association variants.")
    pe.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    pe.add_argument("--variants", nargs="+", required=True)
    pe.add_argument("--only", nargs="*", default=None)
    pe.add_argument(
        "--split-mode",
        default="alternating",
        choices=["alternating", "contiguous", "block"],
    )
    pe.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    cams = discover_cameras()
    if a.only:
        cams = [c for c in cams if c.key in set(a.only)]
    if a.cmd == "cache":
        for cam in cams:
            out = a.cache_dir / f"{cam.key}.npz"
            if out.exists():
                print(f"[bench] cached already: {cam.key}")
                continue
            cache = build_cache(cam.camera_dir, model_path=a.model)
            cache.save(out)
            print(f"[bench] {cam.key}: {cache.n_frames} frames, {len(cache.conf)} dets")
        return

    import pose_training.assoc_variants  # noqa: F401

    need_cache = any(v != "deployed" for v in a.variants)
    rows: list[dict[str, Any]] = []
    for cam in cams:
        gold = load_anchor_gold(cam.job_dir, cam.camera_id)
        tp = cam.camera_dir / "tracks_2d.csv"
        tracks = pd.read_csv(tp) if tp.exists() else None
        cache = DetCache.load(a.cache_dir / f"{cam.key}.npz") if need_cache else None
        for v in a.variants:
            rows.append(
                evaluate_camera(
                    cam,
                    v,
                    a.cache_dir,
                    cache=cache,
                    gold=gold,
                    tracks=tracks,
                    split_mode=a.split_mode,
                )
            )
    df = pd.DataFrame(rows)
    if a.out:
        df.to_csv(a.out, index=False)
    print(df.to_string(index=False))
    print("\nMEAN over cameras (plus anchor-weighted *_w)")
    print(_weighted_summary(df).round(3).to_string())


if __name__ == "__main__":
    main()

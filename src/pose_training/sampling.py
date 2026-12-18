"""Sample, deduplicate, and split frames from compressed session videos."""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from video_inference.paths import REPO_ROOT, TRAINING_DATA_DIR

from ._teachers import add_dataclass_args

DEFAULT_VIDEO_DIR = REPO_ROOT / "compressed_video"
DEFAULT_OUTPUT_DIR = TRAINING_DATA_DIR
DEFAULT_TIMING_OUTPUT_DIR = TRAINING_DATA_DIR / "dense"
MANIFEST_FIELDS = [
    "frame_path",
    "participant",
    "angle",
    "split",
    "source_video",
    "source_timestamp_s",
    "dhash",
]
VALID_ANGLES = {"SHORT", "TALL"}
HASH_SIZE = 8
_CLI_SKIP = (
    "output_dir",
    "margin_frac",
    "dedup_mode",
    "all_train",
    "jpeg_quality",
    "ffmpeg_bin",
    "ffprobe_bin",
    "max_videos",
)


@dataclass(frozen=True)
class VideoMeta:
    """Participant and camera angle parsed from a clip filename."""

    participant: str
    angle: str


@dataclass
class SamplingConfig:
    """Configuration for the frame-sampling stage."""

    video_dir: Path = DEFAULT_VIDEO_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    sample_fps: float = 0.2
    max_frames_per_video: int = 150
    margin_frac: float = 0.03
    dedup_threshold: int = 6
    dedup_mode: str = "global"
    n_test_participants: int = 3
    n_val_participants: int = 2
    all_train: bool = False
    jpeg_quality: int = 2
    workers: int = 8
    seed: int = 1234
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    max_videos: Optional[int] = None


def parse_video_name(filename: str) -> VideoMeta:
    """Parse ``<participant>_FULL_<ANGLE>_compressed.mp4`` into participant and angle."""
    parts = Path(filename).stem.split("_")
    if len(parts) < 3 or parts[1].upper() != "FULL":
        raise ValueError(f"Unexpected clip filename: {filename!r}")
    angle = parts[2].upper()
    if angle not in VALID_ANGLES:
        raise ValueError(f"Unknown camera angle in {filename!r}: {angle}")
    return VideoMeta(parts[0], angle)


def evenly_spaced_timestamps(
    duration_s: float, count: int, margin_frac: float = 0.03
) -> List[float]:
    """Return ``count`` timestamps spread evenly across a clip inside margins."""
    if count <= 0 or duration_s <= 0:
        return []
    if count == 1:
        return [duration_s / 2.0]
    lo, hi = duration_s * margin_frac, duration_s * (1.0 - margin_frac)
    return [float(t) for t in np.linspace(lo, hi, count)]


def dhash(image: np.ndarray, hash_size: int = HASH_SIZE) -> int:
    """Compute a 64-bit difference hash of an image."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    val = 0
    for bit in (small[:, 1:] > small[:, :-1]).flatten():
        val = (val << 1) | int(bit)
    return val


def hamming(a: int, b: int) -> int:
    """Return the Hamming distance between two integer hashes."""
    return (a ^ b).bit_count()


def select_indices(hashes: Sequence[int], mode: str, threshold: int) -> List[int]:
    """Choose kept frame indices under ``none``, ``consecutive``, or ``global`` dedup."""
    if mode == "none":
        return list(range(len(hashes)))
    if mode not in ("global", "consecutive"):
        raise ValueError(f"Unknown dedup mode: {mode!r}")
    kept: List[int] = []
    for idx, val in enumerate(hashes):
        if mode == "global":
            if any(hamming(val, hashes[k]) <= threshold for k in kept):
                continue
        elif kept and hamming(val, hashes[kept[-1]]) <= threshold:
            continue
        kept.append(idx)
    return kept


def dedup_indices(hashes: Sequence[int], threshold: int) -> List[int]:
    """Greedily keep frames far from every already-kept frame (global dedup)."""
    return select_indices(hashes, "global", threshold)


def assign_splits(
    participants: Sequence[str], n_test: int, n_val: int, seed: int
) -> Dict[str, str]:
    """Assign each participant to exactly one of train, val, or test."""
    unique = sorted(set(participants))
    if n_test + n_val >= len(unique):
        raise ValueError(
            f"{len(unique)} participants cannot fill test={n_test} + val={n_val}"
        )
    shuffled = list(unique)
    random.Random(seed).shuffle(shuffled)
    return {
        p: ("test" if i < n_test else "val" if i < n_test + n_val else "train")
        for i, p in enumerate(shuffled)
    }


def ffprobe_duration(video: Path, ffprobe_bin: str = "ffprobe") -> float:
    """Return a clip's duration in seconds via ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video),
    ]
    return float(
        subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    )


def extract_frame(
    video: Path,
    timestamp_s: float,
    out_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    jpeg_quality: int = 2,
) -> bool:
    """Extract a single frame at ``timestamp_s`` via ffmpeg, checking return code."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp_s:.3f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-q:v",
        str(jpeg_quality),
        "-y",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0 and out_path.exists()


def timestamps_in_spans(
    spans: Sequence[Tuple[float, float]],
    sample_fps: float,
    max_frames: int,
    margin_frac: float = 0.01,
) -> List[float]:
    """Spread sample timestamps proportionally across valid ``(start_s, end_s)`` spans."""
    total = sum(b - a for a, b in spans)
    if total <= 0:
        return []
    desired = min(max_frames, max(1, int(round(total * sample_fps))))
    raw = [(b - a) / total * desired for a, b in spans]
    counts = [int(v) for v in raw]
    rem = desired - sum(counts)
    for i in sorted(range(len(spans)), key=lambda j: raw[j] - counts[j], reverse=True)[
        :rem
    ]:
        counts[i] += 1
    return sorted(
        a + t
        for (a, b), n in zip(spans, counts)
        for t in evenly_spaced_timestamps(b - a, n, margin_frac)
    )


def _extract_and_dedup(
    video: Path,
    timestamps: Sequence[float],
    stream_name: str,
    participant: str,
    angle: str,
    split: str,
    cfg: SamplingConfig,
) -> List[Dict[str, object]]:
    sdir = cfg.output_dir / "frames" / stream_name
    extracted: List[Dict[str, object]] = []
    for idx, ts in enumerate(timestamps):
        out = sdir / f"{stream_name}_{idx:04d}.jpg"
        if not extract_frame(video, ts, out, cfg.ffmpeg_bin, cfg.jpeg_quality):
            continue
        im = cv2.imread(str(out))
        if im is None:
            out.unlink(missing_ok=True)
            continue
        extracted.append(
            {
                "frame_path": out,
                "participant": participant,
                "angle": angle,
                "split": split,
                "source_video": video.name,
                "source_timestamp_s": round(float(ts), 3),
                "dhash": dhash(im),
            }
        )
    keep = set(
        select_indices(
            [int(r["dhash"]) for r in extracted], cfg.dedup_mode, cfg.dedup_threshold
        )
    )
    rows: List[Dict[str, object]] = []
    for idx, row in enumerate(extracted):
        if idx in keep:
            rows.append(row)
        else:
            Path(str(row["frame_path"])).unlink(missing_ok=True)
    return rows


def _sample_one_video(
    video: Path, meta: VideoMeta, split: str, cfg: SamplingConfig
) -> List[Dict[str, object]]:
    dur = ffprobe_duration(video, cfg.ffprobe_bin)
    n = min(cfg.max_frames_per_video, max(1, int(dur * cfg.sample_fps)))
    stamps = evenly_spaced_timestamps(dur, n, cfg.margin_frac)
    return _extract_and_dedup(
        video,
        stamps,
        f"{meta.participant}_{meta.angle}",
        meta.participant,
        meta.angle,
        split,
        cfg,
    )


def sample_one_session(
    session: Any, cfg: SamplingConfig, split: str = "train"
) -> List[Dict[str, object]]:
    """Sample, extract, and dedup frames inside one session's valid spans."""
    stamps = timestamps_in_spans(
        session.sampling_spans(),
        cfg.sample_fps,
        cfg.max_frames_per_video,
        cfg.margin_frac,
    )
    return _extract_and_dedup(
        session.video_path,
        stamps,
        session.session_id,
        session.participant_id,
        session.camera,
        split,
        cfg,
    )


def _split_map(participants: Sequence[str], cfg: SamplingConfig) -> Dict[str, str]:
    return (
        {p: "train" for p in participants}
        if cfg.all_train
        else assign_splits(
            participants, cfg.n_test_participants, cfg.n_val_participants, cfg.seed
        )
    )


def _run_parallel_sampling(
    items: Sequence[Any],
    fn: Callable[[Any], List[Dict[str, object]]],
    cfg: SamplingConfig,
) -> Path:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        for fut in as_completed(pool.submit(fn, it) for it in items):
            rows.extend(fut.result())
    rows.sort(key=lambda r: (str(r["source_video"]), str(r["frame_path"])))
    mpath = cfg.output_dir / "frame_manifest.csv"
    with mpath.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows({**r, "frame_path": str(r["frame_path"])} for r in rows)
    return mpath


def sample_sessions(sessions: Sequence[Any], config: SamplingConfig) -> Path:
    """Window-aware sampling over timing sessions with participant-disjoint splits."""
    usable = [s for s in sessions if s.is_sampleable]
    if not usable:
        raise ValueError("No sampleable sessions (need a video and a valid span).")
    splits = _split_map([s.participant_id for s in usable], config)
    return _run_parallel_sampling(
        usable,
        lambda s: sample_one_session(s, config, splits[s.participant_id]),
        config,
    )


def sample_dataset(config: SamplingConfig) -> Path:
    """Run the full clip-sampling stage and write ``frame_manifest.csv``."""
    vids = sorted(config.video_dir.glob("*.mp4"))[: config.max_videos]
    if not vids:
        raise FileNotFoundError(f"No .mp4 clips found in {config.video_dir}")
    metas = [(v, parse_video_name(v.name)) for v in vids]
    splits = _split_map([m.participant for _, m in metas], config)
    return _run_parallel_sampling(
        metas,
        lambda vm: _sample_one_video(vm[0], vm[1], splits[vm[1].participant], config),
        config,
    )


def summarize_manifest(manifest_path: Path) -> str:
    """Return a short per-split / per-angle summary of a manifest."""
    with manifest_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_s, by_a, parts = {}, {}, {}
    for r in rows:
        by_s[r["split"]] = by_s.get(r["split"], 0) + 1
        by_a[r["angle"]] = by_a.get(r["angle"], 0) + 1
        parts.setdefault(r["split"], set()).add(r["participant"])
    lines = [f"Total kept frames: {len(rows)}"] + [
        f"  {s}: {by_s.get(s, 0)} frames, {len(parts.get(s, set()))} participant(s)"
        for s in ("train", "val", "test")
    ]
    return "\n".join(lines + [f"  by angle: {by_a}"])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sample and deduplicate training frames.")
    add_dataclass_args(p, SamplingConfig(), skip=_CLI_SKIP)
    p.add_argument("--output-dir", default=None, type=str)
    p.add_argument(
        "--dedup-mode", default=None, choices=["none", "consecutive", "global"]
    )
    p.add_argument("--all-train", action="store_true")
    p.add_argument("--max-videos", default=None, type=int)
    p.add_argument("--use-timing", action="store_true")
    p.add_argument("--xlsx", default=None, type=str)
    return p


def main() -> None:
    a = build_arg_parser().parse_args()
    out = (
        Path(a.output_dir)
        if a.output_dir
        else (DEFAULT_TIMING_OUTPUT_DIR if a.use_timing else DEFAULT_OUTPUT_DIR)
    )
    cfg = SamplingConfig(
        video_dir=Path(a.video_dir),
        output_dir=out,
        sample_fps=a.sample_fps,
        max_frames_per_video=a.max_frames_per_video,
        dedup_threshold=a.dedup_threshold,
        dedup_mode=a.dedup_mode or ("none" if a.use_timing else "global"),
        n_test_participants=a.n_test_participants,
        n_val_participants=a.n_val_participants,
        all_train=a.all_train,
        workers=a.workers,
        seed=a.seed,
        max_videos=a.max_videos,
    )
    if a.use_timing:
        from .timing import DEFAULT_XLSX, load_session_timings

        manifest = sample_sessions(
            load_session_timings(
                Path(a.xlsx) if a.xlsx else DEFAULT_XLSX, cfg.video_dir
            ),
            cfg,
        )
    else:
        manifest = sample_dataset(cfg)
    print(f"Wrote manifest: {manifest}\n{summarize_manifest(manifest)}")


if __name__ == "__main__":
    main()

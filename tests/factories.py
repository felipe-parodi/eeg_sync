"""Shared synthetic data, session, portal, and ML-stub factories for tests."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from portal.jobs import PortalJobConfig, SessionBlock, write_status

TORSO_KPS: tuple[str, ...] = ("kp_005", "kp_006", "kp_011", "kp_012")
TORSO_OFFSETS: tuple[tuple[float, float], ...] = (
    (-10.0, -5.0),
    (10.0, -5.0),
    (-10.0, 5.0),
    (10.0, 5.0),
)
COCO17_KPS: tuple[str, ...] = tuple(f"kp_{i:03d}" for i in range(17))
_DEFAULT_TRACKS = (
    {"track_id": 0, "track_label": "parent", "bbox": (10.0, 20.0, 110.0, 220.0)},
    {"track_id": 1, "track_label": "child", "bbox": (200.0, 100.0, 260.0, 220.0)},
)


def make_tracks_df(
    n_frames: int = 10,
    fps: float = 5.0,
    tracks: Sequence[dict[str, Any]] | None = None,
    *,
    timestamps: Sequence[float] | None = None,
    frame_indices: Sequence[int] | None = None,
    interpolated: bool | None = None,
) -> pd.DataFrame:
    """Build a ``tracks_2d`` DataFrame (defaults to parent=0, child=1)."""
    if timestamps is not None:
        ts_list = [float(t) for t in timestamps]
        f_list = (
            [int(f) for f in frame_indices]
            if frame_indices is not None
            else list(range(len(ts_list)))
        )
    else:
        f_list = (
            [int(f) for f in frame_indices]
            if frame_indices is not None
            else list(range(n_frames))
        )
        ts_list = [f / fps for f in f_list]

    rows: list[dict[str, Any]] = []
    for f_idx, ts in zip(f_list, ts_list):
        for spec in _DEFAULT_TRACKS if tracks is None else tracks:
            if spec.get("frames") is not None and f_idx not in spec["frames"]:
                continue
            tid = int(spec["track_id"])
            default_lbl = (
                "parent" if tid == 0 else ("child" if tid == 1 else f"person_{tid:02d}")
            )
            if spec.get("bbox_fn") is not None:
                x1, y1, x2, y2 = spec["bbox_fn"](f_idx)
            elif "bbox" in spec:
                x1, y1, x2, y2 = spec["bbox"]
            else:
                x1, y1, x2, y2 = (
                    spec.get("x1", 10.0),
                    spec.get("y1", 20.0),
                    spec.get("x2", 110.0),
                    spec.get("y2", 220.0),
                )
            row: dict[str, Any] = {
                "frame_idx": f_idx,
                "timestamp_s": ts,
                "track_id": tid,
                "track_label": spec.get("track_label", default_lbl),
                "bbox_x1": float(x1),
                "bbox_y1": float(y1),
                "bbox_x2": float(x2),
                "bbox_y2": float(y2),
                "bbox_confidence": float(spec.get("conf", 0.9)),
            }
            if interpolated is not None:
                row["interpolated"] = bool(spec.get("interpolated", interpolated))
            rows.append(row)
    return pd.DataFrame(rows)


def write_tracks_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Write ``make_tracks_df(**kwargs)`` to ``path`` and return the DataFrame."""
    df = make_tracks_df(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def make_pose_df(
    parent_centroids: Sequence[tuple[float, float]] | None = None,
    child_centroids: Sequence[tuple[float, float]] | None = None,
    *,
    n_frames: int = 10,
    fps: float = 5.0,
    parent_id: int = 0,
    child_id: int = 1,
    parent_xy: tuple[float, float] = (300.0, 300.0),
    child_xy: tuple[float, float] = (500.0, 300.0),
    keypoints: Sequence[str] = TORSO_KPS,
    timestamps: Sequence[float] | None = None,
    conf: float = 0.9,
    noise_std: float = 0.0,
    seed: int = 0,
    use_role_labels: bool = False,
) -> pd.DataFrame:
    """Build a synthetic ``pose_3d`` DataFrame for two people."""
    if parent_centroids is None:
        parent_centroids = [parent_xy] * (
            len(timestamps) if timestamps is not None else n_frames
        )
    if child_centroids is None:
        child_centroids = [child_xy] * len(parent_centroids)
    ts_list = (
        [float(t) for t in timestamps]
        if timestamps is not None
        else [i / fps for i in range(len(parent_centroids))]
    )
    rng = np.random.default_rng(seed) if noise_std > 0 else None
    is_torso = tuple(keypoints) == TORSO_KPS
    rows: list[dict[str, Any]] = []
    for f_idx, (ts, p_xy, c_xy) in enumerate(
        zip(ts_list, parent_centroids, child_centroids)
    ):
        for tid, role, (bx, by) in (
            (parent_id, "parent", p_xy),
            (child_id, "child", c_xy),
        ):
            label = role if use_role_labels else f"person_{tid:02d}"
            for k_idx, kp_name in enumerate(keypoints):
                ox, oy = (
                    TORSO_OFFSETS[k_idx]
                    if is_torso
                    else (float(k_idx), float(k_idx * 2))
                )
                dx = float(rng.normal(0.0, noise_std)) if rng is not None else 0.0
                dy = float(rng.normal(0.0, noise_std)) if rng is not None else 0.0
                rows.append(
                    {
                        "frame_idx": f_idx,
                        "timestamp_s": ts,
                        "track_id": tid,
                        "track_label": label,
                        "keypoint_name": kp_name,
                        "x_m": bx + ox + dx,
                        "y_m": by + oy + dy,
                        "z_m": 0.0,
                        "keypoint_confidence": conf,
                    }
                )
    return pd.DataFrame(rows)


def make_body_pose(
    timestamps: Sequence[float] | np.ndarray,
    parent_dx: Sequence[float] | np.ndarray,
    child_dx: Sequence[float] | np.ndarray,
    *,
    child_conf: float = 0.9,
    parent_conf: float = 0.9,
    low_conf_jitter: float = 0.0,
    torso_height: float = 100.0,
    keypoints: Sequence[str] = COCO17_KPS,
    seed: int = 0,
) -> pd.DataFrame:
    """Build a multi-keypoint body pose DataFrame with controlled horizontal motion."""
    rng = np.random.default_rng(seed)
    base_y = {
        "kp_005": 100.0,
        "kp_006": 100.0,
        "kp_011": 100.0 + torso_height,
        "kp_012": 100.0 + torso_height,
    }
    rows: list[dict[str, Any]] = []
    for f_idx, (t, pdx, cdx) in enumerate(zip(timestamps, parent_dx, child_dx)):
        for tid, label, base_x, dx, kp_conf in (
            (0, "parent", 200.0, pdx, parent_conf),
            (1, "child", 400.0, cdx, child_conf),
        ):
            for k_idx, kp_name in enumerate(keypoints):
                x_val = base_x + float(dx) + (k_idx % 3) * 5.0
                if low_conf_jitter > 0 and kp_conf < 0.3:
                    x_val += float(rng.normal(0.0, low_conf_jitter))
                rows.append(
                    {
                        "frame_idx": f_idx,
                        "timestamp_s": float(t),
                        "track_id": tid,
                        "track_label": label,
                        "keypoint_name": kp_name,
                        "x_m": x_val,
                        "y_m": base_y.get(kp_name, 80.0 + k_idx * 5.0),
                        "z_m": 0.0,
                        "keypoint_confidence": kp_conf,
                    }
                )
    return pd.DataFrame(rows)


def make_gaze_df(
    n_frames: int,
    parent_peaks: Sequence[tuple[float, float]],
    child_peaks: Sequence[tuple[float, float]],
    *,
    parent_id: int = 0,
    child_id: int = 1,
    fps: float = 5.0,
    timestamps: Sequence[float] | None = None,
    inout_score: float = 0.9,
    peak_value: float = 0.8,
) -> pd.DataFrame:
    """Build a synthetic ``gaze_heatmap.csv`` DataFrame."""
    ts_list = (
        [float(t) for t in timestamps]
        if timestamps is not None
        else [i / fps for i in range(n_frames)]
    )
    return pd.DataFrame(
        [
            {
                "frame_idx": i,
                "timestamp_s": ts_list[i],
                "track_id": tid,
                "gaze_peak_x": float(gx),
                "gaze_peak_y": float(gy),
                "gaze_peak_value": peak_value,
                "inout_score": inout_score,
                "head_source": "keypoints",
            }
            for i in range(n_frames)
            for tid, (gx, gy) in (
                (parent_id, parent_peaks[i]),
                (child_id, child_peaks[i]),
            )
        ]
    )


def make_heatmaps(
    n_frames: int,
    parent_peaks: Sequence[tuple[int, int]],
    child_peaks: Sequence[tuple[int, int]],
    *,
    parent_id: int = 0,
    child_id: int = 1,
    size: int = 64,
    sigma: float = 5.0,
) -> tuple[np.ndarray, list[str]]:
    """Build Gaussian synthetic gaze heatmaps matching the ``.npz`` format."""
    yy, xx = np.mgrid[:size, :size]
    denom = 2.0 * sigma * sigma
    hms, keys = [], []
    for i in range(n_frames):
        for tid, (py, px) in ((parent_id, parent_peaks[i]), (child_id, child_peaks[i])):
            hms.append(
                np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / denom).astype(np.float32)
            )
            keys.append(f"f{i:06d}_t{tid}")
    return np.stack(hms), keys


def make_camera_dir(
    root: Path,
    camera_id: str = "camera_a",
    *,
    n_frames: int = 10,
    fps: float = 5.0,
    start_s: float = 0.0,
    image_size: tuple[int, int] = (32, 24),
    with_jpegs: bool = False,
    with_tracks: bool = False,
    tracks_name: str = "tracks_2d_smooth.csv",
    with_extraction_info: bool = False,
) -> Path:
    """Create a synthetic camera directory with ``frames/frame_index.csv``."""
    cam_dir = root / camera_id
    frames_dir = cam_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    width, height = image_size
    index_rows = []
    for i in range(n_frames):
        name = f"frame_{i + 1:06d}.jpg"
        index_rows.append(
            {"frame_idx": i, "timestamp_s": start_s + i / fps, "image_name": name}
        )
        if with_jpegs:
            cv2.imwrite(
                str(frames_dir / name),
                np.full((height, width, 3), (i * 15) % 255, dtype=np.uint8),
            )
    pd.DataFrame(index_rows).to_csv(frames_dir / "frame_index.csv", index=False)
    if with_extraction_info:
        (frames_dir / "extraction_info.json").write_text(
            json.dumps(
                {
                    "fps": fps,
                    "source_fps": fps * 2,
                    "step": 2,
                    "width": width,
                    "height": height,
                }
            ),
            encoding="utf-8",
        )
    if with_tracks:
        ts_list = [r["timestamp_s"] for r in index_rows]
        write_tracks_csv(
            cam_dir / tracks_name,
            timestamps=ts_list,
            frame_indices=[int(round(t * fps)) for t in ts_list],
            interpolated=False,
        )
    return cam_dir


def make_session_dir(
    root: Path,
    session_id: str,
    coverages: Sequence[float] = (0.9,),
    *,
    cameras: tuple[str, ...] = ("camera_a",),
    quality: Sequence[str] | None = None,
    blocks: Sequence[str] | None = None,
) -> Path:
    """Create a processed session folder with ``session_metrics.csv``."""
    session = root / session_id
    for camera in cameras:
        (session / camera).mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(
        {
            "session_id": session_id,
            "camera_id": cameras[0],
            "block": (
                list(blocks)
                if blocks is not None
                else [f"block{i}" for i in range(len(coverages))]
            ),
            "coverage_both": list(coverages),
        }
    )
    if quality is not None:
        table["quality_verdict"] = list(quality)
    table.to_csv(session / "session_metrics.csv", index=False)
    return session


def make_report_camera(
    session_dir: Path,
    camera_id: str,
    coverage: float,
    *,
    blocks: list[dict[str, Any]] | None = None,
    with_gaze: bool = True,
    with_overlay: bool = True,
    anchors_used: int = 10,
) -> Path:
    """Create a camera folder with JSON summaries ready for ``session_report``."""
    cam = session_dir / camera_id
    cam.mkdir(parents=True, exist_ok=True)
    if blocks is None:
        blocks = [
            {
                "block": "grocery",
                "block_start_s": 100.0,
                "block_end_s": 200.0,
                "block_frames": 601,
                "frames_with_both": int(601 * coverage),
                "coverage_both": coverage,
                "low_coverage": coverage < 0.5,
                "proximity_mean": 120.0,
                "xcorr_mean": 0.5,
            }
        ]
    (cam / "pose_metrics_summary.json").write_text(json.dumps(blocks), encoding="utf-8")
    if with_gaze:
        (cam / "gaze_metrics_summary.json").write_text(
            json.dumps(
                [
                    {"block": b["block"], "n_frames": 300, "mutual_gaze_pct": 2.0}
                    for b in blocks
                ]
            ),
            encoding="utf-8",
        )
    (cam / "two_person_summary.json").write_text(
        json.dumps({"anchors_used": anchors_used, "share_with_both": 0.7}),
        encoding="utf-8",
    )
    if with_overlay:
        (cam / f"overlay_{blocks[0]['block']}.mp4").write_bytes(b"")
    return cam


def make_job_config(
    tmp_path: Path,
    *,
    job_id: str = "job-001",
    session_id: str = "P001c",
    two_cameras: bool = True,
    blocks: list[SessionBlock] | None = None,
    include_gaze: bool = True,
    **overrides: Any,
) -> PortalJobConfig:
    """Build a standard ``PortalJobConfig`` rooted under ``tmp_path``."""
    kwargs: dict[str, Any] = {
        "job_id": job_id,
        "session_id": session_id,
        "video_a": tmp_path / "camera_a_rapid.mp4",
        "video_b": tmp_path / "camera_b_rapid.mp4" if two_cameras else None,
        "job_dir": tmp_path / job_id,
        "output_root": tmp_path / "output",
        "session_config_path": tmp_path / job_id / "session_config.json",
        "blocks": (
            blocks
            if blocks is not None
            else [SessionBlock(name="free_play", start_s=100.0, end_s=220.0)]
        ),
        "include_gaze": include_gaze,
    }
    kwargs.update(overrides)
    return PortalJobConfig(**kwargs)


def make_portal_job(
    root: Path,
    job_id: str = "job-001",
    session_id: str = "1012",
    *,
    state: str = "complete",
    message: str = "Done.",
    status_extra: dict[str, Any] | None = None,
    log_text: str | None = None,
    with_config: bool = True,
    zip_bytes: bytes | None = None,
) -> Path:
    """Create a ``portal_jobs/<job_id>`` folder with status, config, and optional zip."""
    job_dir = root / "portal_jobs" / job_id
    write_status(job_dir, {"state": state, "message": message, **(status_extra or {})})
    if with_config:
        (job_dir / "job_config.json").write_text(
            json.dumps({"session_id": session_id}), encoding="utf-8"
        )
    if log_text is not None:
        (job_dir / "job.log").write_text(log_text, encoding="utf-8")
    if zip_bytes is not None:
        (job_dir / f"{session_id}_results.zip").write_bytes(zip_bytes)
    return job_dir


def make_person_record(
    box: Sequence[float] = (10.0, 20.0, 50.0, 90.0),
    conf: float = 0.9,
    kpts: list[list[float]] | None = None,
    *,
    kp_conf: float = 0.9,
    source: str | None = None,
) -> dict[str, Any]:
    """Build a pose-training person dict with 17 keypoints."""
    if kpts is None:
        x1, y1, x2, y2 = (float(v) for v in box)
        cx = (x1 + x2) / 2.0
        kpts = [[cx, y1 + (y2 - y1) * (i / 16.0), kp_conf] for i in range(17)]
    rec: dict[str, Any] = {
        "bbox_xyxy": [float(v) for v in box],
        "box_conf": float(conf),
        "keypoints": kpts,
    }
    if source is not None:
        rec["source"] = source
    return rec


class FakeTensor:
    """Minimal torch-like tensor stub exposing ``.cpu().numpy()``."""

    def __init__(self, arr: Any) -> None:
        self._arr = np.asarray(arr)

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class FakeBoxes:
    """Minimal Ultralytics ``result.boxes`` stub."""

    def __init__(self, xyxy: Any, conf: Any, cls: Any = None) -> None:
        self.xyxy = FakeTensor(np.asarray(xyxy, dtype=float))
        self.conf = FakeTensor(np.asarray(conf, dtype=float))
        if cls is not None:
            self.cls = FakeTensor(np.asarray(cls, dtype=float))

    def __len__(self) -> int:
        return len(self.xyxy.numpy())


class FakeKeypoints:
    """Minimal Ultralytics ``result.keypoints`` stub."""

    def __init__(self, xy: Any, conf: Any | None = None) -> None:
        self.xy = FakeTensor(np.asarray(xy, dtype=float))
        self.conf = (
            FakeTensor(np.asarray(conf, dtype=float)) if conf is not None else None
        )


class FakeResult:
    """Minimal Ultralytics prediction result stub."""

    def __init__(
        self, boxes: FakeBoxes | None, keypoints: FakeKeypoints | None = None
    ) -> None:
        self.boxes = boxes
        self.keypoints = keypoints


def make_fake_supervision() -> types.SimpleNamespace:
    """Build a minimal stand-in for the ``supervision`` module."""

    class _Detections:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _ByteTrack:
        last_kwargs: dict[str, Any] = {}

        def __init__(self, **kwargs: Any) -> None:
            _ByteTrack.last_kwargs = kwargs
            self._next = 0

        def update_with_detections(
            self, detections: _Detections
        ) -> types.SimpleNamespace:
            n = len(detections.kwargs["xyxy"])
            ids = np.arange(self._next, self._next + n, dtype=int)
            self._next += n
            return types.SimpleNamespace(tracker_id=ids)

    return types.SimpleNamespace(Detections=_Detections, ByteTrack=_ByteTrack)


def install_fake_boxmot(
    monkeypatch: Any, *, det_inds: Sequence[int], track_ids: Sequence[int]
) -> type:
    """Install a fake ``boxmot`` module in ``sys.modules`` and return its ``BotSort``."""

    class _TrackResults(np.ndarray):
        @property
        def det_ind(self) -> np.ndarray:
            return np.asarray(self[:, 7], dtype=int)

        @property
        def id(self) -> np.ndarray:
            return np.asarray(self[:, 4], dtype=int)

        def __new__(cls, rows: Any) -> _TrackResults:
            return np.asarray(rows, dtype=np.float32).reshape(-1, 8).view(cls)

    class _BotSort:
        last_kwargs: dict[str, Any] = {}

        def __init__(self, **kwargs: Any) -> None:
            _BotSort.last_kwargs = kwargs

        def update(self, dets: np.ndarray, img: np.ndarray) -> _TrackResults:
            return _TrackResults(
                [
                    [0, 0, 10, 10, tid, 0.9, 0, di]
                    for di, tid in zip(det_inds, track_ids)
                ]
            )

    monkeypatch.setitem(sys.modules, "boxmot", types.SimpleNamespace(BotSort=_BotSort))
    return _BotSort

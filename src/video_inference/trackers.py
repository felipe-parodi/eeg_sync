"""Per-frame multi-object tracker adapters (supervision ByteTrack, boxmot BoT-SORT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Protocol

import numpy as np


class TrackerAdapter(Protocol):
    """Uniform per-frame tracker interface returning one ID (or ``None``) per detection."""

    def assign(
        self, detections_xyxy: np.ndarray, confidences: np.ndarray, image: np.ndarray
    ) -> List[Optional[int]]: ...


@dataclass
class SupervisionByteTrackAdapter:
    """Wraps ``supervision.ByteTrack`` with index-safe ID back-mapping."""

    lost_track_buffer: int = 60
    frame_rate: float = 30.0
    _tracker: object = field(default=None, init=False, repr=False)
    _sv_module: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        import supervision as sv

        self._sv_module = sv
        self._tracker = sv.ByteTrack(
            lost_track_buffer=self.lost_track_buffer, frame_rate=float(self.frame_rate)
        )

    def assign(
        self, detections_xyxy: np.ndarray, confidences: np.ndarray, image: np.ndarray
    ) -> List[Optional[int]]:
        sv, n = self._sv_module, len(detections_xyxy)
        if n == 0:
            empty = (
                sv.Detections.empty()
                if hasattr(sv.Detections, "empty")
                else sv.Detections(
                    xyxy=np.zeros((0, 4)),
                    confidence=np.zeros(0),
                    class_id=np.zeros(0, int),
                    data={"det_idx": np.zeros(0, int)},
                )
            )
            self._tracker.update_with_detections(empty)
            return []
        det = sv.Detections(
            xyxy=np.asarray(detections_xyxy, dtype=float),
            confidence=np.asarray(confidences, dtype=float),
            class_id=np.zeros(n, dtype=int),
            data={"det_idx": np.arange(n, dtype=int)},
        )
        tracked = self._tracker.update_with_detections(det)
        ids = getattr(tracked, "tracker_id", None)
        out: List[Optional[int]] = [None] * n
        if ids is None:
            return out
        ids_list = np.asarray(ids).tolist()
        tdata = getattr(tracked, "data", None)
        if isinstance(tdata, dict) and "det_idx" in tdata:
            for di, tid in zip(
                np.asarray(tdata["det_idx"], dtype=int).tolist(), ids_list
            ):
                if 0 <= di < n and tid is not None:
                    out[di] = int(tid)
        else:
            for i, tid in enumerate(ids_list[:n]):
                out[i] = int(tid) if tid is not None else None
        return out


@dataclass
class BoxmotBotSortAdapter:
    """Wraps ``boxmot`` BoT-SORT (motion + ReID appearance)."""

    lost_track_buffer: int = 16
    frame_rate: float = 8.0
    device: str = "cpu"
    reid_weights: Optional[Path] = None
    half: bool = False
    _tracker: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        from boxmot.reid.core.reid import ReID
        from boxmot.trackers.botsort.botsort import BotSort

        reid = ReID(path=self.reid_weights, device=self.device, half=self.half).model
        if hasattr(reid, "warmup"):
            reid.warmup()
        self._tracker = BotSort(
            reid_model=reid,
            with_reid=True,
            track_buffer=int(self.lost_track_buffer),
            frame_rate=int(self.frame_rate),
        )

    def assign(
        self, detections_xyxy: np.ndarray, confidences: np.ndarray, image: np.ndarray
    ) -> List[Optional[int]]:
        n = len(detections_xyxy)
        out: List[Optional[int]] = [None] * n
        img = np.asarray(image) if image is not None else np.zeros((1, 1, 3), np.uint8)
        if n == 0:
            self._tracker.update(np.empty((0, 6), np.float32), img)
            return out
        dets = np.zeros((n, 6), np.float32)
        dets[:, :4] = np.asarray(detections_xyxy, np.float32)
        dets[:, 4] = np.asarray(confidences, np.float32)
        tracked = self._tracker.update(dets, img)
        if tracked is None or len(tracked) == 0:
            return out
        for di, tid in zip(
            np.asarray(tracked.det_ind, int).tolist(),
            np.asarray(tracked.id, int).tolist(),
        ):
            if 0 <= di < n:
                out[di] = int(tid)
        return out


def make_tracker(
    backend: str, name: str, frame_rate: float, device: str = "cpu"
) -> TrackerAdapter:
    """Construct a tracker adapter for ``(backend, name)``."""
    b, n = (backend or "").lower(), (name or "").lower()
    if b == "roboflow" and n == "bytetrack":
        return SupervisionByteTrackAdapter(lost_track_buffer=60, frame_rate=frame_rate)
    if b == "boxmot" and n == "botsort":
        return BoxmotBotSortAdapter(
            max(8, int(round(frame_rate * 2.0))), frame_rate, device
        )
    raise ValueError(
        f"Unsupported tracker backend={backend!r} name={name!r}. "
        "Supported: ('roboflow','bytetrack'), ('boxmot','botsort')."
    )

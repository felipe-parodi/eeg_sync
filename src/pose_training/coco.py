"""COCO-17 keypoint constants shared across the pose-training pipeline."""

from __future__ import annotations

from typing import List, Tuple

NUM_KEYPOINTS = 17

# Canonical COCO-17 ordering (indices 0-4 are the head group used by gaze_analysis).
KEYPOINT_NAMES: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# Horizontal-flip left/right swap table (written to Ultralytics data.yaml).
FLIP_IDX: List[int] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

SKELETON_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

OKS_SIGMAS: List[float] = [
    0.026,
    0.025,
    0.025,
    0.035,
    0.035,
    0.079,
    0.079,
    0.072,
    0.072,
    0.062,
    0.062,
    0.107,
    0.107,
    0.087,
    0.087,
    0.089,
    0.089,
]


def validate_flip_idx() -> None:
    """Raise ValueError if FLIP_IDX is not a valid involution of 0..16."""
    if sorted(FLIP_IDX) != list(range(NUM_KEYPOINTS)):
        raise ValueError("FLIP_IDX must be a permutation of range(NUM_KEYPOINTS)")
    if any(FLIP_IDX[mapped] != idx for idx, mapped in enumerate(FLIP_IDX)):
        raise ValueError("FLIP_IDX must be its own inverse (an involution)")

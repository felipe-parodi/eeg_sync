"""Video inference helpers (schema, device routing, tracking)."""

from .device import resolve_device, resolve_inference_mode
from .schema import ValidationResult, validate_session_output
from .tracking import (
    AssignedDetection,
    TwoPersonTrackerState,
    assign_two_person_tracks,
    bbox_iou,
)

__all__ = [
    "AssignedDetection",
    "TwoPersonTrackerState",
    "ValidationResult",
    "assign_two_person_tracks",
    "bbox_iou",
    "resolve_device",
    "resolve_inference_mode",
    "validate_session_output",
]

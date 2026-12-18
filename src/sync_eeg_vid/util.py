"""Utility helpers shared across the sync_eeg_vid package."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Union

try:
    import cv2
except ImportError:
    cv2 = None


def _validate_file_exists(filepath: Union[str, Path]) -> Path:
    """Validate that ``filepath`` exists and is a regular file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    if not path.is_file():
        raise ValueError(f"Not a file: {filepath}")
    return path


def _require_cv2() -> None:
    """Raise an informative error if OpenCV is unavailable."""
    if cv2 is None:
        raise ImportError(
            "OpenCV is required for video features. Install: pip install opencv-python"
        )


def parse_timestamp(timestamp: Union[str, float, int]) -> float:
    """Parse ``H:MM:SS(.ms)``, ``M:SS(.ms)``, or numeric seconds into seconds."""
    if isinstance(timestamp, (int, float)):
        val = float(timestamp)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"Invalid timestamp: {timestamp}")
        return val

    text = str(timestamp).strip()
    if not text:
        raise ValueError("Invalid timestamp format: empty string")
    try:
        if ":" in text:
            parts = text.split(":")
            if len(parts) not in (2, 3) or any(
                p.strip().startswith(("-", "+")) for p in parts
            ):
                raise ValueError("Expected non-negative 'M:SS' or 'H:MM:SS'")
            h, m, s = (
                (0, int(parts[0]), float(parts[1]))
                if len(parts) == 2
                else (int(parts[0]), int(parts[1]), float(parts[2]))
            )
            if not math.isfinite(s) or h < 0 or m < 0 or s < 0 or s >= 60:
                raise ValueError("Invalid timestamp component")
            if len(parts) == 3 and m >= 60:
                raise ValueError("Minutes must be < 60")
            return h * 3600.0 + m * 60.0 + s
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp format: {text}") from exc
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Invalid timestamp format: {text}")
    return val


def format_time(seconds: float) -> str:
    """Format seconds as ``[-]M:SS.mmm`` with proper sign and rounding carry."""
    if not math.isfinite(seconds):
        return str(seconds)
    total_ms = round(abs(seconds) * 1000)
    sign = "-" if seconds < 0 and total_ms > 0 else ""
    mins, rem_ms = divmod(total_ms, 60_000)
    return f"{sign}{mins}:{rem_ms / 1000:06.3f}"


def ask_yes_no(prompt: str) -> bool:
    """Prompt until the user enters y/yes or n/no."""
    while True:
        resp = input(f"{prompt} (y/n): ").strip().lower()
        if resp in ("y", "yes"):
            return True
        if resp in ("n", "no"):
            return False
        print(f"  Invalid input '{resp}'. Please enter 'y' or 'n'.")


def _strip_quotes(filepath: str) -> str:
    """Strip matching outer quotes or unescape macOS ``\\ `` spaces."""
    text = filepath.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1]
    return text.replace(r"\ ", " ")


def ask_file_path(
    prompt: str, must_exist: bool = True, optional: bool = False
) -> Optional[str]:
    """Prompt for a file path with validation; returns ``None`` if optional & blank."""
    hint = "Press ENTER to skip" if optional else "Paste path or drag-and-drop"
    while True:
        raw = input(f"\n{prompt}\n({hint})\n-> ").strip()
        if not raw:
            if optional:
                return None
            print("  Please enter a file path.")
            continue
        if raw.startswith(prompt):
            raw = raw[len(prompt) :].lstrip(" :")
        cleaned = _strip_quotes(raw)
        path = Path(cleaned)
        if must_exist and not path.is_file():
            msg = "Path is not a file" if path.exists() else "File not found"
            print(f"  {msg}: {cleaned}")
            continue
        return str(path)

"""Utility helpers shared across the sync_eeg_vid package."""

import math
from pathlib import Path
from typing import Union

try:
    import cv2
except ImportError:
    cv2 = None


def _validate_file_exists(filepath: Union[str, Path]) -> Path:
    """Validate that a file exists and return Path object."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    if not path.is_file():
        raise ValueError(f"Not a file: {filepath}")
    return path


def _require_cv2() -> None:
    """Require OpenCV for interactive video operations."""
    if cv2 is None:
        raise ImportError(
            "OpenCV is required for video synchronization features. "
            "Install with: pip install opencv-python"
        )


def parse_timestamp(timestamp: Union[str, float, int]) -> float:
    """
    Parse human-readable timestamp to seconds.

    Accepts formats:
    - "1:23" -> 83.0 seconds (1 min 23 sec)
    - "1:23.5" -> 83.5 seconds
    - "1:15:30" -> 4530.0 seconds (1 hr 15 min 30 sec)
    - "1:15:30.25" -> 4530.25 seconds
    - "83" or 83 -> 83.0 seconds

    Args:
        timestamp: Timestamp in various formats

    Returns:
        Timestamp in seconds

    Raises:
        ValueError: If timestamp format is invalid or non-finite/negative
    """
    if isinstance(timestamp, bool):
        raise ValueError(f"Invalid timestamp format: {timestamp}")

    if isinstance(timestamp, (int, float)):
        value = float(timestamp)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid timestamp: {timestamp}")
        return value

    text = str(timestamp).strip()
    if not text:
        raise ValueError(f"Invalid timestamp format: {timestamp}")

    if ":" in text:
        try:
            parts = [part.strip() for part in text.split(":")]
            if len(parts) not in (2, 3) or any(
                not p or p.startswith("-") for p in parts
            ):
                raise ValueError(
                    "Timestamp must be in format 'M:SS', 'M:SS.ms', 'H:MM:SS', or 'H:MM:SS.ms'"
                )
            if len(parts) == 2:
                minutes = int(parts[0])
                seconds = float(parts[1])
                if minutes < 0 or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError(f"Invalid timestamp format: {timestamp}")
                return minutes * 60 + seconds

            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
            if (
                hours < 0
                or not (0 <= minutes < 60)
                or not math.isfinite(seconds)
                or seconds < 0
            ):
                raise ValueError(f"Invalid timestamp format: {timestamp}")
            return hours * 3600 + minutes * 60 + seconds
        except (ValueError, IndexError) as e:
            raise ValueError(f"Invalid timestamp format: {timestamp}") from e
    else:
        try:
            value = float(text)
        except ValueError as e:
            raise ValueError(f"Invalid timestamp format: {timestamp}") from e
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid timestamp format: {timestamp}")
        return value


def format_time(seconds: float) -> str:
    """
    Format seconds as M:SS.mmm string.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted string like "1:23.456"
    """
    if not math.isfinite(seconds):
        raise ValueError(f"Cannot format non-finite time: {seconds}")
    total_ms = int(round(abs(seconds) * 1000))
    sign = "-" if seconds < 0 and total_ms > 0 else ""
    mins, rem_ms = divmod(total_ms, 60_000)
    secs = rem_ms / 1000.0
    return f"{sign}{mins}:{secs:06.3f}"


def ask_yes_no(prompt: str) -> bool:
    """
    Ask a yes/no question with validation.

    Args:
        prompt: Question to ask (without y/n suffix)

    Returns:
        True if yes, False if no
    """
    while True:
        response = input(f"{prompt} (y/n): ").strip().lower()
        if response in ["y", "yes"]:
            return True
        elif response in ["n", "no"]:
            return False
        else:
            print(f"  ⚠ Invalid input '{response}'. Please enter 'y' or 'n'.")


def _strip_quotes(filepath: str) -> str:
    """
    Clean a user-entered file path by stripping surrounding quotes and
    unescaping POSIX drag-and-drop backslash-escaped spaces.

    Accepts both quoted and unquoted paths containing spaces.

    Args:
        filepath: Raw file path string

    Returns:
        Normalized file path string
    """
    filepath = filepath.strip()

    # Strip matching surrounding single or double quotes
    if len(filepath) >= 2 and (
        (filepath[0] == '"' and filepath[-1] == '"')
        or (filepath[0] == "'" and filepath[-1] == "'")
    ):
        filepath = filepath[1:-1].strip()

    # Unescape macOS/POSIX drag-and-drop backslash-escaped spaces (e.g. My\ Folder)
    if r"\ " in filepath:
        is_windows_drive = len(filepath) >= 2 and filepath[1] == ":"
        unescaped = filepath.replace(r"\ ", " ")
        if not is_windows_drive or (
            not Path(filepath).exists() and Path(unescaped).exists()
        ):
            filepath = unescaped

    return filepath


def ask_file_path(prompt: str, must_exist: bool = True) -> str:
    """
    Ask for a file path with validation.

    Args:
        prompt: Question to ask
        must_exist: If True, file must exist

    Returns:
        Valid file path as string
    """
    while True:
        print(f"\n{prompt}")
        print("(Paste path then press ENTER, or type manually)")
        print("→ ", end="", flush=True)

        response = input().strip()

        if not response:
            print("  ⚠ Please enter a file path.")
            continue

        # Clean up pasted text that might include the prompt
        # This happens when terminals include prompt text in paste
        if response.startswith(prompt):
            response = response[len(prompt) :].strip()
            # Also remove leading colon if present
            if response.startswith(":"):
                response = response[1:].strip()

        # Strip surrounding quotes / drag-and-drop escapes (unquoted spaces are allowed)
        response = _strip_quotes(response)

        path = Path(response)

        if must_exist:
            if not path.exists():
                print(f"  ⚠ File not found: {response}")
                print("    Please check the path and try again.")
                continue
            if not path.is_file():
                print(f"  ⚠ Path is not a file: {response}")
                continue

        return str(path)

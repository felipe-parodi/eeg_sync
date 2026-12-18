"""EEG file I/O: reading, parsing, and sync-pulse detection."""

import glob
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .util import _validate_file_exists

# EEG data constants
DEFAULT_IR_COLUMN = "Analog Channel 0"
IR_BASELINE_VALUE = 257
IR_BASELINE_TOLERANCE = 10.0
DEFAULT_MIN_CONSECUTIVE_SAMPLES = 2
DEFAULT_CHUNK_SIZE = 50_000
HEADER_COMMENT_CHAR = "%"
DEFAULT_SAMPLE_RATE = 250  # Hz
NUM_EEG_CHANNELS = 8


def _read_eeg_sample_rate(filepath: Path) -> int:
    """
    Extract sample rate from EEG file header.

    Args:
        filepath: Path to EEG .txt file

    Returns:
        Sample rate in Hz

    Raises:
        ValueError: If sample rate not found in header
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(HEADER_COMMENT_CHAR):
                if "Sample Rate" in line:
                    try:
                        # Extract from format: "%Sample Rate = 250 Hz" or "250.0 Hz"
                        rate_str = line.split("=")[1].strip().split(" ")[0]
                        rate = int(round(float(rate_str)))
                        if rate <= 0:
                            raise ValueError(f"Sample rate must be positive: {rate}")
                        return rate
                    except (IndexError, ValueError) as e:
                        raise ValueError(
                            f"Could not parse sample rate from line: {line}"
                        ) from e
            elif line.strip():
                break
    raise ValueError("Sample rate not found in file header")


def _read_eeg_header(filepath: Path) -> Tuple[int, int, List[str]]:
    """
    Read EEG file header and extract metadata.

    Args:
        filepath: Path to EEG .txt file

    Returns:
        Tuple of (sample_rate, header_lines, column_names)

    Raises:
        ValueError: If required header information is missing
    """
    sample_rate = None
    header_lines = 0
    column_names = []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if line.startswith(HEADER_COMMENT_CHAR):
                header_lines += 1
                if "Sample Rate" in line:
                    try:
                        rate_str = line.split("=")[1].strip().split(" ")[0]
                        sample_rate = int(round(float(rate_str)))
                    except (IndexError, ValueError) as e:
                        raise ValueError(f"Could not parse sample rate: {line}") from e
            elif not stripped:
                header_lines += 1
            else:
                # First non-comment, non-blank line should contain column names
                if "Sample Index" in line:
                    raw_names = [col.strip() for col in line.split(",")]
                    # Handle duplicate column names
                    column_names = _make_unique_column_names(raw_names)
                    header_lines += 1
                break

    if sample_rate is None or sample_rate <= 0:
        raise ValueError("Sample rate not found in file header")
    if not column_names:
        raise ValueError("Column headers not found in file")

    return sample_rate, header_lines, column_names


def _make_unique_column_names(names: List[str]) -> List[str]:
    """
    Make column names unique by appending suffix to duplicates.

    Args:
        names: List of potentially duplicate names

    Returns:
        List of unique names
    """
    unique_names = []
    name_counts = {}

    for name in names:
        if name in name_counts:
            name_counts[name] += 1
            unique_names.append(f"{name}_{name_counts[name]}")
        else:
            name_counts[name] = 0
            unique_names.append(name)

    return unique_names


def _find_non_baseline_mask(
    values: pd.Series,
    baseline_value: float,
    baseline_tolerance: float = IR_BASELINE_TOLERANCE,
) -> pd.Series:
    """
    Return a mask for finite values that differ from baseline beyond tolerance.

    Guards against NaN and +/-inf with ``np.isfinite`` and rejects small
    ADC noise (e.g., 1-LSB fluctuations around baseline).
    """
    if baseline_tolerance < 0 or not np.isfinite(baseline_tolerance):
        raise ValueError(
            f"baseline_tolerance must be finite and non-negative: {baseline_tolerance}"
        )
    tol = max(float(baseline_tolerance), 1e-6)
    numeric_values = pd.to_numeric(values, errors="coerce")
    arr = numeric_values.to_numpy(dtype=float, copy=False)
    finite_mask = np.isfinite(arr)
    is_baseline = np.isclose(
        arr,
        baseline_value,
        rtol=0.0,
        atol=tol,
        equal_nan=False,
    )
    return pd.Series(finite_mask & ~is_baseline, index=numeric_values.index)


def _iter_raw_ir_chunks(
    filepath: Path,
    header_lines: int,
    column_names: List[str],
    ir_blaster_column: str,
    chunksize: int,
) -> Iterator[pd.Series]:
    """Stream the IR column from a raw EEG text file in chunks."""
    read_kwargs = {
        "skiprows": header_lines,
        "names": column_names,
        "index_col": False,
        "comment": HEADER_COMMENT_CHAR,
        "chunksize": chunksize,
        "low_memory": False,
    }
    try:
        with pd.read_csv(
            filepath, usecols=[ir_blaster_column], **read_kwargs
        ) as reader:
            for chunk in reader:
                yield chunk[ir_blaster_column]
        return
    except (ValueError, pd.errors.ParserError):
        # Fallback for unusual/ragged raw formats where usecols fails
        with pd.read_csv(filepath, **read_kwargs) as reader:
            for chunk in reader:
                if ir_blaster_column not in chunk.columns:
                    raise ValueError(
                        f"IR blaster column '{ir_blaster_column}' not found. "
                        f"Available columns: {list(chunk.columns)}"
                    )
                yield chunk[ir_blaster_column]


def find_sync_from_raw_eeg(
    filepath: Union[str, Path],
    ir_blaster_column: str = DEFAULT_IR_COLUMN,
    baseline_value: float = IR_BASELINE_VALUE,
    baseline_tolerance: float = IR_BASELINE_TOLERANCE,
    min_consecutive_samples: int = DEFAULT_MIN_CONSECUTIVE_SAMPLES,
    chunksize: int = DEFAULT_CHUNK_SIZE,
) -> float:
    """
    Find IR blaster synchronization pulse in raw OpenBCI EEG file.

    Streams only the IR column in chunks and debounces the pulse by requiring
    a sustained departure from baseline (beyond ``baseline_tolerance`` for at
    least ``min_consecutive_samples`` consecutive finite samples).

    Args:
        filepath: Path to raw OpenBCI .txt data file
        ir_blaster_column: Name of column containing IR data
        baseline_value: Baseline value of IR signal (off state)
        baseline_tolerance: Minimum absolute deviation from baseline to count as pulse
        min_consecutive_samples: Minimum consecutive non-baseline samples required
        chunksize: Number of rows to read per chunk

    Returns:
        Timestamp in seconds of first sync pulse

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is invalid or no sync pulse found
    """
    if min_consecutive_samples < 1:
        raise ValueError("min_consecutive_samples must be at least 1")
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1")
    if not np.isfinite(baseline_value):
        raise ValueError(f"baseline_value must be finite: {baseline_value}")

    filepath = _validate_file_exists(filepath)

    # Read header information
    sample_rate, header_lines, column_names = _read_eeg_header(filepath)

    # Validate IR column exists before streaming data
    if ir_blaster_column not in column_names:
        raise ValueError(
            f"IR blaster column '{ir_blaster_column}' not found. "
            f"Available columns: {list(column_names)}"
        )

    # Stream IR column in chunks and detect the first debounced pulse
    row_offset = 0
    run_length = 0
    run_start_idx = 0
    last_true_idx = -2

    try:
        for ir_chunk in _iter_raw_ir_chunks(
            filepath, header_lines, column_names, ir_blaster_column, chunksize
        ):
            mask = _find_non_baseline_mask(
                ir_chunk, baseline_value, baseline_tolerance=baseline_tolerance
            ).to_numpy(dtype=bool, copy=False)

            if mask.any():
                true_indices = np.flatnonzero(mask)
                for rel_idx in true_indices:
                    global_idx = row_offset + int(rel_idx)
                    if run_length > 0 and global_idx == last_true_idx + 1:
                        run_length += 1
                    else:
                        run_length = 1
                        run_start_idx = global_idx
                    last_true_idx = global_idx
                    if run_length >= min_consecutive_samples:
                        sync_timestamp = float(run_start_idx / sample_rate)
                        if not np.isfinite(sync_timestamp):
                            raise ValueError(
                                f"Calculated sync timestamp is not finite: {sync_timestamp}"
                            )
                        return sync_timestamp
            else:
                run_length = 0

            row_offset += len(mask)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Failed to read EEG data: {e}") from e

    raise ValueError("No sync pulse found in file")


def _iter_csv_ir_chunks(filepath: Path, chunksize: int) -> Iterator[pd.DataFrame]:
    """Stream 'Time (sec)' and 'Value' columns from a cleaned IR CSV in chunks."""
    try:
        with pd.read_csv(
            filepath,
            usecols=["Time (sec)", "Value"],
            chunksize=chunksize,
            low_memory=False,
        ) as reader:
            for chunk in reader:
                yield chunk
        return
    except (ValueError, pd.errors.ParserError):
        # Fallback for unusual CSV layouts where usecols fails
        with pd.read_csv(filepath, chunksize=chunksize, low_memory=False) as reader:
            for chunk in reader:
                yield chunk


def find_sync_from_csv(
    filepath: Union[str, Path],
    baseline_value: float = IR_BASELINE_VALUE,
    baseline_tolerance: float = IR_BASELINE_TOLERANCE,
    min_consecutive_samples: int = 1,
    chunksize: int = DEFAULT_CHUNK_SIZE,
) -> float:
    """
    Find IR blaster synchronization pulse in cleaned CSV file.

    CSV files contain pre-cleaned IR blaster data with noise removed.
    This is FASTER and MORE RELIABLE than parsing raw .txt files.

    CSV format:
        Time (sec),Value
        0.0,257.0
        0.004,257.0
        ...
        81.344,1      # IR pulse (consecutive 1s)
        81.348,1

    Args:
        filepath: Path to cleaned CSV file
        baseline_value: Baseline value of IR signal (257.0 = off)
        baseline_tolerance: Minimum absolute deviation from baseline to count as pulse
        min_consecutive_samples: Minimum consecutive non-baseline samples required
        chunksize: Number of rows to read per chunk

    Returns:
        Timestamp in seconds of first sync pulse

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is invalid or no sync pulse found
    """
    if min_consecutive_samples < 1:
        raise ValueError("min_consecutive_samples must be at least 1")
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1")
    if not np.isfinite(baseline_value):
        raise ValueError(f"baseline_value must be finite: {baseline_value}")

    filepath = _validate_file_exists(filepath)

    try:
        # Validate columns from header without loading the entire file
        header = pd.read_csv(filepath, nrows=0)
        if "Time (sec)" not in header.columns or "Value" not in header.columns:
            raise ValueError(
                f"CSV must have 'Time (sec)' and 'Value' columns. "
                f"Found: {list(header.columns)}"
            )

        row_offset = 0
        run_length = 0
        run_start_time: Optional[float] = None
        last_true_idx = -2

        for chunk in _iter_csv_ir_chunks(filepath, chunksize):
            mask = _find_non_baseline_mask(
                chunk["Value"], baseline_value, baseline_tolerance=baseline_tolerance
            ).to_numpy(dtype=bool, copy=False)

            if mask.any():
                times = pd.to_numeric(chunk["Time (sec)"], errors="coerce").to_numpy(
                    dtype=float, copy=False
                )
                true_indices = np.flatnonzero(mask)
                for rel_idx in true_indices:
                    global_idx = row_offset + int(rel_idx)
                    if run_length > 0 and global_idx == last_true_idx + 1:
                        run_length += 1
                    else:
                        run_length = 1
                        run_start_time = float(times[int(rel_idx)])
                    last_true_idx = global_idx
                    if run_length >= min_consecutive_samples:
                        if run_start_time is None or not np.isfinite(run_start_time):
                            raise ValueError(
                                f"Sync pulse timestamp is not finite: {run_start_time}"
                            )
                        return run_start_time
            else:
                run_length = 0

            row_offset += len(mask)

        raise ValueError(f"No IR pulse found (all valid values are {baseline_value})")

    except FileNotFoundError:
        raise
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {e}") from e


def find_sync_pulse(
    filepath: Union[str, Path], prefer_csv: bool = True
) -> Tuple[float, str]:
    """
    Find IR blaster sync pulse, auto-detecting file type.

    Tries to find matching CSV file (cleaner data) or falls back to TXT.

    Args:
        filepath: Path to EEG file (.txt or .csv)
        prefer_csv: If True, look for CSV file first

    Returns:
        Tuple of (sync_timestamp, file_used)

    Raises:
        FileNotFoundError: If no valid file found
        ValueError: If sync pulse not found
    """
    path = _validate_file_exists(filepath)
    suffix = path.suffix.lower()
    csv_errors = []
    txt_errors = []

    def _unique_paths(paths: List[Path]) -> List[Path]:
        unique = []
        seen = set()
        for p in paths:
            p_str = str(p)
            if p_str in seen:
                continue
            seen.add(p_str)
            unique.append(p)
        return unique

    def _derive_txt_candidates_from_csv(csv_path: Path) -> List[Path]:
        candidates = [csv_path.with_suffix(".txt")]
        stem = csv_path.stem

        # Remove common CSV suffix patterns to recover the raw TXT stem.
        for token in ["fixed_irBlaster", "irBlaster"]:
            token_idx = stem.find(token)
            if token_idx != -1:
                raw_stem = stem[:token_idx].rstrip(" _-")
                if raw_stem:
                    candidates.append(csv_path.with_name(f"{raw_stem}.txt"))
                    candidates.extend(
                        sorted(csv_path.parent.glob(f"{glob.escape(raw_stem)}*.txt"))
                    )
        return _unique_paths(candidates)

    # Try CSV first when requested.
    csv_candidates: List[Path] = []
    if prefer_csv:
        if suffix == ".csv":
            csv_candidates = [path]
        elif suffix in [".txt", ""]:
            base_name = path.stem
            csv_candidates = sorted(
                path.parent.glob(f"{glob.escape(base_name)}*irBlaster.csv")
            )

        for csv_path in _unique_paths(csv_candidates):
            if not csv_path.exists():
                continue
            try:
                sync_time = find_sync_from_csv(csv_path)
                return sync_time, f"CSV: {csv_path.name}"
            except (FileNotFoundError, ValueError) as e:
                csv_errors.append(f"{csv_path.name}: {e}")
                print(f"  ⚠ CSV read failed: {e}")
                print("  → Falling back to TXT file...")

    # Fall back to TXT candidates.
    txt_candidates: List[Path] = []
    if suffix in [".txt", ""]:
        txt_candidates = [path]
    elif suffix == ".csv":
        txt_candidates = _derive_txt_candidates_from_csv(path)
    else:
        raise FileNotFoundError(
            f"Unsupported EEG file extension '{path.suffix}'. Use .txt or .csv."
        )

    for txt_path in _unique_paths(txt_candidates):
        if not txt_path.exists():
            continue
        try:
            sync_time = find_sync_from_raw_eeg(txt_path)
            return sync_time, f"TXT: {txt_path.name}"
        except (FileNotFoundError, ValueError) as e:
            txt_errors.append(f"{txt_path.name}: {e}")

    # If an explicit .csv was passed with prefer_csv=False and no TXT matched, try it
    if not prefer_csv and suffix == ".csv" and path.exists():
        try:
            sync_time = find_sync_from_csv(path)
            return sync_time, f"CSV: {path.name}"
        except (FileNotFoundError, ValueError) as e:
            csv_errors.append(f"{path.name}: {e}")

    # Report why sync extraction failed.
    error_lines = csv_errors + txt_errors
    if error_lines:
        joined = "\n  - ".join(error_lines)
        raise ValueError(f"Could not find sync pulse. Details:\n  - {joined}")

    raise FileNotFoundError(
        "No valid EEG file found for sync extraction. " f"Started from: {filepath}"
    )


def extract_eeg_segment(
    eeg_filepath: Union[str, Path],
    video_start: float,
    video_end: float,
    eeg_video_offset: float,
) -> pd.DataFrame:
    """
    Extract EEG data segment corresponding to a video time range.

    Args:
        eeg_filepath: Path to raw EEG .txt file
        video_start: Start time in video (seconds)
        video_end: End time in video (seconds)
        eeg_video_offset: Offset from sync_eeg_to_video result

    Returns:
        DataFrame with EEG data and time columns

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is invalid or time range invalid
    """
    filepath = _validate_file_exists(eeg_filepath)

    if not (
        np.isfinite(video_start)
        and np.isfinite(video_end)
        and np.isfinite(eeg_video_offset)
    ):
        raise ValueError("video_start, video_end, and eeg_video_offset must be finite.")

    if video_end <= video_start:
        raise ValueError(
            "Invalid video time range: video_end must be greater than video_start."
        )

    # Convert video time to EEG time
    # video_time = eeg_time + offset -> eeg_time = video_time - offset
    eeg_start = video_start - eeg_video_offset
    eeg_end = video_end - eeg_video_offset

    if eeg_start < 0:
        raise ValueError(
            f"Calculated EEG start time is negative: {eeg_start:.2f}s. "
            "Check your offset and video times."
        )

    # Read header
    sample_rate, header_lines, column_names = _read_eeg_header(filepath)

    # Read data
    data = pd.read_csv(
        filepath,
        skiprows=header_lines,
        names=column_names,
        index_col=False,
        comment=HEADER_COMMENT_CHAR,
        low_memory=False,
    )

    # Calculate sample indices
    start_sample = int(eeg_start * sample_rate)
    end_sample = int(eeg_end * sample_rate)

    if start_sample >= len(data):
        raise ValueError(f"Start sample {start_sample} exceeds data length {len(data)}")

    # Extract segment
    end_sample = min(end_sample, len(data))
    segment = data.iloc[start_sample:end_sample].copy()

    # Add time columns
    segment["Time_EEG"] = np.arange(len(segment)) / sample_rate + eeg_start
    segment["Time_Video"] = segment["Time_EEG"] + eeg_video_offset

    return segment

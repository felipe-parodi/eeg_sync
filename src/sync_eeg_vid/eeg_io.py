"""EEG file I/O: streaming header/data parsing and debounced IR pulse detection."""

from __future__ import annotations

import glob
import math
import warnings
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .util import _validate_file_exists

DEFAULT_IR_COLUMN = "Analog Channel 0"
IR_BASELINE_VALUE = 257
IR_PULSE_DELTA = 50.0
HEADER_COMMENT_CHAR = "%"
DEFAULT_SAMPLE_RATE = 250  # Hz
NUM_EEG_CHANNELS = 8
CHUNK_SIZE = 50_000
_CSV_OPTS: dict[str, Any] = {
    "index_col": False,
    "low_memory": False,
    "encoding": "utf-8",
    "encoding_errors": "replace",
}


def _make_unique_column_names(names: List[str]) -> List[str]:
    """Disambiguate duplicate header names by appending ``_1``, ``_2``, etc."""
    counts: dict[str, int] = {}
    out: List[str] = []
    for name in names:
        n = counts.get(name, -1) + 1
        counts[name] = n
        out.append(f"{name}_{n}" if n else name)
    return out


def _read_eeg_header(filepath: Path) -> Tuple[int, int, List[str]]:
    """Read OpenBCI ``.txt`` header -> ``(sample_rate, header_lines, cols)``."""
    sr: Optional[int] = None
    header_lines = 0
    cols: List[str] = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(HEADER_COMMENT_CHAR):
                header_lines += 1
                if "Sample Rate" in line:
                    try:
                        sr = int(round(float(line.split("=")[1].strip().split()[0])))
                    except (IndexError, ValueError) as exc:
                        raise ValueError(
                            f"Could not parse sample rate: {line}"
                        ) from exc
            elif not line.strip():
                header_lines += 1
            else:
                if "Sample Index" in line:
                    cols = _make_unique_column_names(
                        [c.strip() for c in line.split(",")]
                    )
                    header_lines += 1
                break
    if not sr or sr <= 0:
        raise ValueError("Sample rate not found in file header")
    if not cols:
        raise ValueError("Column headers not found in file")
    return sr, header_lines, cols


def _count_dropped_packets(
    series: pd.Series, prev_idx: Optional[int] = None
) -> Tuple[int, Optional[int]]:
    """Count OpenBCI mod-256 ``Sample Index`` gaps in a chunk."""
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.int64)
    if vals.size == 0:
        return 0, prev_idx
    arr = np.concatenate(([prev_idx], vals)) if prev_idx is not None else vals
    diffs = (arr[1:] - arr[:-1] - 1) % 256 if arr.size > 1 else np.empty(0, np.int64)
    return int(diffs.sum()), int(vals[-1])


def _load_raw_eeg(
    filepath: Union[str, Path],
    *,
    usecols: Optional[List[str]] = None,
    skiprows_extra: int = 0,
    nrows: Optional[int] = None,
) -> Tuple[pd.DataFrame, int]:
    """Load raw OpenBCI EEG data (or a slice) with hardened CSV options."""
    path = _validate_file_exists(filepath)
    sr, hdr, cols = _read_eeg_header(path)
    try:
        df = pd.read_csv(
            path,
            skiprows=hdr + skiprows_extra,
            nrows=nrows,
            names=cols,
            usecols=usecols,
            comment=HEADER_COMMENT_CHAR,
            **_CSV_OPTS,
        )
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=usecols or cols)
    except Exception as exc:
        raise ValueError(f"Failed to read EEG data: {exc}") from exc
    return df, sr


def _find_non_baseline_mask(
    values: pd.Series, baseline_value: float, min_delta: float = IR_PULSE_DELTA
) -> pd.Series:
    """Boolean mask for finite values deviating from baseline by ``min_delta``."""
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(arr)
    active = (
        valid & (np.abs(arr - baseline_value) >= min_delta)
        if min_delta > 0
        else valid & ~np.isclose(arr, baseline_value, rtol=0.0, atol=1e-6)
    )
    return pd.Series(active, index=values.index)


def _find_debounced_onset(
    mask: np.ndarray, min_consec: int, run_len: int, run_start: int, offset: int
) -> Tuple[Optional[int], int, int]:
    """Find first run of ``>= min_consec`` True values across chunks."""
    if not mask.any():
        return None, 0, -1
    if min_consec <= 1:
        return offset + int(np.argmax(mask)), 0, -1
    padded = np.concatenate(([False], mask, [False]))
    ch = np.flatnonzero(padded[1:] != padded[:-1])
    eff_len, eff_start = 0, -1
    for s, e in zip(ch[0::2], ch[1::2]):
        if s == 0 and run_len > 0:
            eff_start, eff_len = run_start, run_len + int(e - s)
        else:
            eff_start, eff_len = offset + int(s), int(e - s)
        if eff_len >= min_consec:
            return eff_start, 0, -1
    return (None, eff_len, eff_start) if mask[-1] else (None, 0, -1)


def _scan_chunks(
    reader: Iterable[pd.DataFrame],
    val_col: str,
    baseline: float,
    min_delta: float,
    min_consec: int,
    *,
    time_col: Optional[str] = None,
    count_drops: bool = False,
) -> Tuple[Optional[float], int]:
    """Stream chunks for first debounced pulse; returns ``(idx_or_time, dropped)``."""
    offset = run_len = dropped = 0
    run_start, prev_idx, carry_t = -1, None, None
    for chunk in reader:
        if time_col and (time_col not in chunk.columns or val_col not in chunk.columns):
            raise ValueError(
                f"CSV needs '{time_col}' & '{val_col}'; got {list(chunk.columns)}"
            )
        if count_drops:
            d_c, prev_idx = _count_dropped_packets(chunk["Sample Index"], prev_idx)
            dropped += d_c
        mask = _find_non_baseline_mask(chunk[val_col], baseline, min_delta).to_numpy()
        prev_start = run_start
        onset, run_len, run_start = _find_debounced_onset(
            mask, min_consec, run_len, run_start, offset
        )
        if onset is not None:
            if not time_col:
                return float(onset), dropped
            if onset < offset and carry_t is not None:
                return carry_t, dropped
            val = pd.to_numeric(chunk[time_col].iloc[onset - offset], errors="coerce")
            return float(val), dropped
        if time_col:
            if run_len > 0 and run_start != prev_start:
                v = pd.to_numeric(
                    chunk[time_col].iloc[run_start - offset], errors="coerce"
                )
                carry_t = float(v)
            elif run_len == 0:
                carry_t = None
        offset += len(chunk)
    return None, dropped


def find_sync_from_raw_eeg(
    filepath: Union[str, Path],
    ir_blaster_column: str = DEFAULT_IR_COLUMN,
    baseline_value: float = IR_BASELINE_VALUE,
    min_delta: float = IR_PULSE_DELTA,
    min_consecutive: int = 2,
) -> float:
    """Stream raw OpenBCI ``.txt`` to find the first debounced IR sync pulse."""
    path = _validate_file_exists(filepath)
    sr, hdr, cols = _read_eeg_header(path)
    if ir_blaster_column not in cols:
        raise ValueError(f"IR column '{ir_blaster_column}' not found in {cols}")
    has_idx = "Sample Index" in cols
    usecols = list(
        dict.fromkeys((["Sample Index"] if has_idx else []) + [ir_blaster_column])
    )
    try:
        reader = pd.read_csv(
            path,
            skiprows=hdr,
            names=cols,
            usecols=usecols,
            comment=HEADER_COMMENT_CHAR,
            chunksize=CHUNK_SIZE,
            **_CSV_OPTS,
        )
        onset, dropped = _scan_chunks(
            reader,
            ir_blaster_column,
            baseline_value,
            min_delta,
            min_consecutive,
            count_drops=has_idx,
        )
    except pd.errors.EmptyDataError:
        onset, dropped = None, 0
    except Exception as exc:
        raise ValueError(f"Failed to read EEG data: {exc}") from exc

    if dropped > 0:
        msg = f"{path.name}: {dropped} dropped OpenBCI packet(s) before sync (~{dropped/sr:.3f}s)."
        warnings.warn(msg, UserWarning, stacklevel=2)
    if onset is None:
        raise ValueError("No sync pulse found in file")
    ts = onset / sr
    if not math.isfinite(ts):
        raise ValueError(f"Sync pulse timestamp is not finite: {ts}")
    return ts


def find_sync_from_csv(
    filepath: Union[str, Path],
    baseline_value: float = IR_BASELINE_VALUE,
    min_delta: float = IR_PULSE_DELTA,
    min_consecutive: int = 1,
) -> float:
    """Stream cleaned IR-blaster CSV (``Time (sec)``, ``Value``) for first pulse."""
    path = _validate_file_exists(filepath)
    try:
        reader = pd.read_csv(path, chunksize=CHUNK_SIZE, **_CSV_OPTS)
        found, _ = _scan_chunks(
            reader,
            "Value",
            baseline_value,
            min_delta,
            min_consecutive,
            time_col="Time (sec)",
        )
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file: {exc}") from exc
    if found is None:
        raise ValueError(f"No IR pulse found (all valid values are {baseline_value})")
    if not math.isfinite(found):
        raise ValueError(f"Sync pulse timestamp is not finite: {found}")
    return found


def _derive_txt_candidates(csv_path: Path) -> List[Path]:
    """Infer matching raw ``.txt`` EEG paths from an IR-blaster ``.csv`` path."""
    cands = [csv_path.with_suffix(".txt")]
    for tok in ("fixed_irBlaster", "irBlaster"):
        idx = csv_path.stem.find(tok)
        if idx != -1:
            stem = csv_path.stem[:idx].rstrip(" _-")
            if stem:
                cands.append(csv_path.with_name(f"{stem}.txt"))
                cands.extend(sorted(csv_path.parent.glob(f"{glob.escape(stem)}*.txt")))
    return list(dict.fromkeys(cands))


def find_sync_pulse(
    filepath: Union[str, Path], prefer_csv: bool = True
) -> Tuple[float, str]:
    """Auto-detect EEG file type and return ``(sync_timestamp, source_label)``."""
    path = _validate_file_exists(filepath)
    suf = path.suffix.lower()
    if suf not in (".txt", ".csv", ""):
        raise FileNotFoundError(
            f"Unsupported EEG extension '{path.suffix}'. Use .txt or .csv."
        )

    cands: List[Tuple[str, Path]] = []
    if suf == ".csv":
        txts = [("txt", p) for p in _derive_txt_candidates(path)]
        cands = ([("csv", path)] + txts) if prefer_csv else (txts + [("csv", path)])
    else:
        if prefer_csv:
            pat = f"{glob.escape(path.stem)}*irBlaster.csv"
            cands.extend(("csv", p) for p in sorted(path.parent.glob(pat)))
        cands.append(("txt", path))

    errors: List[str] = []
    for kind, cand in list(dict.fromkeys(cands)):
        if not cand.exists():
            continue
        try:
            fn = find_sync_from_csv if kind == "csv" else find_sync_from_raw_eeg
            return fn(cand), f"{kind.upper()}: {cand.name}"
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"{cand.name}: {exc}")
            if kind == "csv":
                print(f"  CSV read failed: {exc}\n  -> Falling back to TXT file...")

    if errors:
        raise ValueError("Could not find sync pulse:\n  - " + "\n  - ".join(errors))
    raise FileNotFoundError(f"No valid EEG file found starting from: {filepath}")


def extract_eeg_segment(
    eeg_filepath: Union[str, Path],
    video_start: float,
    video_end: float,
    eeg_video_offset: float,
) -> pd.DataFrame:
    """Extract EEG segment aligned to ``[video_start, video_end]`` via streaming slice."""
    path = _validate_file_exists(eeg_filepath)
    if video_end <= video_start:
        raise ValueError(
            "Invalid video time range: video_end must be greater than video_start."
        )
    eeg_start, eeg_end = video_start - eeg_video_offset, video_end - eeg_video_offset
    if eeg_start < 0:
        raise ValueError(f"Calculated EEG start time is negative: {eeg_start:.2f}s.")

    sr, _, _ = _read_eeg_header(path)
    s0, s1 = int(eeg_start * sr), int(eeg_end * sr)
    n_req = max(0, s1 - s0)
    seg, _ = _load_raw_eeg(path, skiprows_extra=s0, nrows=n_req)
    if seg.empty:
        raise ValueError(f"Start sample {s0} exceeds data length")
    if len(seg) < n_req:
        warnings.warn(
            f"{path.name}: requested {n_req}, got {len(seg)} (EOF).",
            UserWarning,
            stacklevel=2,
        )
    if "Sample Index" in seg.columns:
        dropped, _ = _count_dropped_packets(seg["Sample Index"])
        if dropped > 0:
            warnings.warn(
                f"{path.name}: {dropped} dropped OpenBCI packet(s).",
                UserWarning,
                stacklevel=2,
            )

    seg = seg.copy()
    seg.index = pd.RangeIndex(s0, s0 + len(seg))
    seg["Time_EEG"] = (s0 + np.arange(len(seg))) / sr
    seg["Time_Video"] = seg["Time_EEG"] + eeg_video_offset
    return seg

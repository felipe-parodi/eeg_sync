"""Load per-session analysis windows and multi-person exclusions from timing xlsx."""

from __future__ import annotations

import argparse
import csv
import datetime
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from video_inference.paths import REPO_ROOT, TRAINING_DATA_DIR

DEFAULT_XLSX = REPO_ROOT / "compressed_video" / "Timing_20 Participants.xlsx"
DEFAULT_VIDEO_DIR = REPO_ROOT / "compressed_video"
DEFAULT_SHEET = "AllParticipants"
TASK_COLUMNS = (
    ("grocery", "grocery_start", "grocery_end"),
    ("storybook", "storybook_start", "storybook_end"),
)
CAMERA_TO_ID = {"SHORT": "camera_a", "TALL": "camera_b"}
_TIME = re.compile(r"(?:(\d+):)?(\d{1,3}):(\d{2})")
_RANGE = re.compile(r"((?:\d+:)?\d{1,3}:\d{2})\s*[-–]\s*((?:\d+:)?\d{1,3}:\d{2})")
MANUAL_EXCLUSIONS: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = {
    ("1018", "SHORT"): [("23:40", "31:06", "EEG headband re-fit gap")],
    ("1018", "TALL"): [("23:18", "31:05", "EEG headband re-fit gap")],
}
_KEYS = (
    "participant_id",
    "camera",
    "grocery_start",
    "grocery_end",
    "storybook_start",
    "storybook_end",
    "notes",
)


def parse_mmss(value: object) -> Optional[float]:
    """Return seconds for the first ``MM:SS``, ``MMM:SS``, or ``HH:MM:SS`` in ``value``."""
    if value is None:
        return None
    if isinstance(value, datetime.timedelta):
        return float(value.total_seconds())
    if isinstance(value, datetime.time):
        return float(value.hour * 3600 + value.minute * 60 + value.second)
    m = _TIME.search(str(value))
    if m is None:
        return None
    hrs = int(m.group(1)) if m.group(1) is not None else 0
    return hrs * 3600 + int(m.group(2)) * 60 + int(m.group(3))


@dataclass(frozen=True)
class TimeWindow:
    """A named task window in compressed-video wall-clock seconds."""

    name: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Exclusion:
    """A span to drop because a third person is visible (or subjects absent)."""

    start_s: float
    end_s: float
    reason: str = ""


@dataclass
class SessionTiming:
    """All timing for one participant x camera session."""

    participant_id: str
    camera: str
    camera_id: str
    video_path: Optional[Path]
    windows: List[TimeWindow] = field(default_factory=list)
    exclusions: List[Exclusion] = field(default_factory=list)
    notes: str = ""

    @property
    def session_id(self) -> str:
        return f"{self.participant_id}_{self.camera}"

    @property
    def is_sampleable(self) -> bool:
        return self.video_path is not None and bool(self.sampling_spans())

    def sampling_spans(self, min_len_s: float = 1.0) -> List[Tuple[float, float]]:
        ws = [(w.start_s, w.end_s) for w in self.windows]
        ex = [(e.start_s, e.end_s) for e in self.exclusions]
        return subtract_exclusions(ws, ex, min_len_s=min_len_s)

    def valid_seconds(self) -> float:
        return sum(b - a for a, b in self.sampling_spans())


def subtract_exclusions(
    spans: Sequence[Tuple[float, float]],
    exclusions: Sequence[Tuple[float, float]],
    min_len_s: float = 1.0,
) -> List[Tuple[float, float]]:
    """Remove exclusion spans from ``spans``, dropping fragments shorter than ``min_len_s``."""
    result: List[Tuple[float, float]] = []
    for start, end in spans:
        frags = [(start, end)]
        for ex0, ex1 in exclusions:
            nxt: List[Tuple[float, float]] = []
            for a, b in frags:
                if ex1 <= a or ex0 >= b:
                    nxt.append((a, b))
                else:
                    if a < ex0:
                        nxt.append((a, ex0))
                    if ex1 < b:
                        nxt.append((ex1, b))
            frags = nxt
        result.extend(f for f in frags if f[1] - f[0] >= min_len_s)
    return sorted(result)


def extra_person_exclusions(notes: str) -> List[Exclusion]:
    """Parse explicit ``Extra Person MM:SS-MM:SS`` ranges from a NOTES cell."""
    if "extra person" not in notes.lower():
        return []
    out: List[Exclusion] = []
    for s_txt, e_txt in _RANGE.findall(notes):
        s, e = parse_mmss(s_txt), parse_mmss(e_txt)
        if s is not None and e is not None and e > s:
            out.append(Exclusion(s, e, "extra person"))
    return out


def _build_windows(row: Dict[str, object]) -> List[TimeWindow]:
    notes = str(row.get("notes") or "")
    note_cut = parse_mmss(_RANGE.sub("", notes))
    windows: List[TimeWindow] = []
    for name, s_key, e_key in TASK_COLUMNS:
        start_s, end_s = parse_mmss(row.get(s_key)), parse_mmss(row.get(e_key))
        if start_s is None:
            continue
        end_s = end_s if end_s is not None else note_cut
        if end_s is not None and end_s > start_s:
            windows.append(TimeWindow(name, start_s, end_s))
    return windows


def build_sessions(
    rows: Sequence[Dict[str, object]], video_dir: Path = DEFAULT_VIDEO_DIR
) -> List[SessionTiming]:
    """Turn raw spreadsheet rows into ``SessionTiming`` records."""
    sessions: List[SessionTiming] = []
    for row in rows:
        pid = str(row.get("participant_id") or "").strip()
        cam = str(row.get("camera") or "").strip().upper()
        if not pid or cam not in CAMERA_TO_ID:
            continue
        wins = _build_windows(row)
        if not wins:
            continue
        notes = str(row.get("notes") or "")
        manual = [
            Exclusion(parse_mmss(a), parse_mmss(b), reason)
            for a, b, reason in MANUAL_EXCLUSIONS.get((pid, cam), [])
        ]
        vp = video_dir / f"{pid}_FULL_{cam}_compressed.mp4"
        sessions.append(
            SessionTiming(
                pid,
                cam,
                CAMERA_TO_ID[cam],
                vp if vp.is_file() else None,
                wins,
                extra_person_exclusions(notes) + manual,
                notes,
            )
        )
    return sessions


def read_xlsx_rows(
    xlsx_path: Path = DEFAULT_XLSX, sheet: str = DEFAULT_SHEET
) -> List[Dict[str, object]]:
    """Read the timing workbook into row dicts (lazy openpyxl import)."""
    import openpyxl

    ws = openpyxl.load_workbook(xlsx_path, data_only=True)[sheet]
    rows = list(ws.iter_rows(values_only=True))
    return [
        {k: (vals[i] if i < len(vals) else None) for i, k in enumerate(_KEYS)}
        for vals in rows[1:]
    ]


def load_session_timings(
    xlsx_path: Path = DEFAULT_XLSX, video_dir: Path = DEFAULT_VIDEO_DIR
) -> List[SessionTiming]:
    """Load and parse all sessions from the timing workbook."""
    return build_sessions(read_xlsx_rows(xlsx_path), video_dir=video_dir)


def _fmt(sec: float) -> str:
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def write_summary_csv(sessions: Sequence[SessionTiming], out_path: Path) -> None:
    """Write a per-session summary CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "session_id",
        "participant_id",
        "camera",
        "camera_id",
        "has_video",
        "windows",
        "exclusions",
        "valid_minutes",
        "sampleable",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for s in sessions:
            ws = "; ".join(
                f"{x.name} {_fmt(x.start_s)}-{_fmt(x.end_s)}" for x in s.windows
            )
            ex = "; ".join(
                f"{_fmt(e.start_s)}-{_fmt(e.end_s)} ({e.reason})" for e in s.exclusions
            )
            w.writerow(
                [
                    s.session_id,
                    s.participant_id,
                    s.camera,
                    s.camera_id,
                    s.video_path is not None,
                    ws,
                    ex,
                    f"{s.valid_seconds() / 60:.2f}",
                    s.is_sampleable,
                ]
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize session timing windows.")
    p.add_argument("--xlsx", default=str(DEFAULT_XLSX), type=str)
    p.add_argument("--video-dir", default=str(DEFAULT_VIDEO_DIR), type=str)
    p.add_argument(
        "--csv", default=str(TRAINING_DATA_DIR / "session_windows.csv"), type=str
    )
    a = p.parse_args()
    sessions = load_session_timings(Path(a.xlsx), Path(a.video_dir))
    usable = [s for s in sessions if s.is_sampleable]
    no_vid = [s for s in sessions if s.video_path is None]
    mins = sum(s.valid_seconds() for s in usable) / 60
    print(
        f"Sessions: {len(sessions)}; sampleable: {len(usable)}; no video: {len(no_vid)}"
    )
    if no_vid:
        print(" ", ", ".join(s.session_id for s in no_vid))
    print(f"Total sampleable footage: {mins:.1f} min")
    write_summary_csv(sessions, Path(a.csv))
    print(f"Wrote {a.csv}")


if __name__ == "__main__":
    main()

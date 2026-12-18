"""One-time move of local data into the ``data/`` + ``models/`` + ``logs/`` layout."""

from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path

FOLDER_MOVES: list[tuple[str, str]] = [
    ("video_inference/output", "data/output"),
    ("video_inference/data/portal_uploads", "data/uploads"),
    ("video_inference/data", "data/videos"),
    ("video_inference/compressed", "data/compressed"),
    ("pose_training/data", "data/training"),
    ("pose_training/runs", "data/runs"),
    ("compressed_video", "data/videos"),
    ("runs", "data/runs"),
]
LOG_FILES = ["portal_server.log", ".portal_tunnel.log", ".portal_tunnel.err.log"]
LEFTOVER_DIRS = ["video_inference", "pose_training"]
CACHE_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def _merge(
    src: Path,
    dst: Path,
    report: dict,
    dry_run: bool,
    skip_names: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Move ``src`` into ``dst`` (cross-drive safe); merge folders; never overwrite."""
    has_skipped = src.is_dir() and any((src / name).exists() for name in skip_names)
    if not dst.exists() and not has_skipped:
        report["moved"].append(f"{src} -> {dst}")
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        return
    if src.is_dir() and (dst.is_dir() or not dst.exists()):
        if not dry_run and not dst.exists():
            dst.mkdir(parents=True, exist_ok=True)
        for child in sorted(src.iterdir()):
            if child.name in skip_names:
                continue
            _merge(child, dst / child.name, report, dry_run)
        if not dry_run and not any(src.iterdir()):
            src.rmdir()
        return
    report["conflicts"].append(f"{src} (already at {dst}; left in place)")


def migrate(root: Path, dry_run: bool = False) -> dict[str, list[str]]:
    """Move old-layout data under ``root`` into ``data/``, ``models/``, and ``logs/``."""
    root = Path(root)
    report: dict[str, list[str]] = {"moved": [], "removed": [], "conflicts": []}
    for old, new in FOLDER_MOVES:
        src = root / old
        if not src.exists():
            continue
        # Never swallow a leftover conflicted portal_uploads dir into data/videos.
        skip = {"portal_uploads"} if old == "video_inference/data" else frozenset()
        _merge(src, root / new, report, dry_run, skip_names=skip)
    for weights in sorted(root.glob("*.pt")):
        dst = root / "models" / weights.name
        if dst.exists():
            if filecmp.cmp(weights, dst, shallow=False):
                report["removed"].append(f"{weights} (identical copy in models/)")
                if not dry_run:
                    weights.unlink()
            else:
                report["conflicts"].append(
                    f"{weights} (differs from {dst}; left in place)"
                )
        else:
            _merge(weights, dst, report, dry_run)
    for name in LOG_FILES:
        if (src := root / name).exists():
            _merge(src, root / "logs" / name, report, dry_run)
    for name in LEFTOVER_DIRS:
        folder = root / name
        if folder.is_dir() and not any(
            p.is_file() and not any(part in CACHE_NAMES for part in p.parts)
            for p in folder.rglob("*")
        ):
            report["removed"].append(f"{folder} (only caches left)")
            if not dry_run:
                shutil.rmtree(folder)
    return report


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="Show the plan only.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root.",
    )
    args = parser.parse_args(argv)
    report = migrate(args.root, dry_run=args.dry_run)
    labels = {
        "moved": "Would move" if args.dry_run else "Moved",
        "removed": "Would remove" if args.dry_run else "Removed",
        "conflicts": "Left in place",
    }
    for key, prefix in labels.items():
        for line in report[key]:
            print(f"{prefix}: {line}")
    if not any(report.values()):
        print("Nothing to move: the folder already uses the new layout.")


if __name__ == "__main__":
    main()

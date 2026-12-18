"""Tests for scripts/migrate_data_layout.py (one-time move to data/, models/, logs/)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "migrate_data_layout.py"
_spec = importlib.util.spec_from_file_location("migrate_data_layout", SCRIPT)
migrate = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
_spec.loader.exec_module(migrate)

OLD_FILES: tuple[tuple[str, str], ...] = (
    ("video_inference/output/1019v3/session_metrics.csv", "x"),
    ("video_inference/output/portal_jobs/job1/status.json", "x"),
    ("video_inference/data/portal_uploads/job1/camera_a.mp4", "x"),
    ("video_inference/data/raw_session.mov", "x"),
    ("video_inference/compressed/a_rapid.mp4", "x"),
    ("pose_training/data/bench_cache/x.npz", "x"),
    ("pose_training/runs/student/weights.pt", "x"),
    ("compressed_video/1019_FULL_SHORT_compressed.mp4", "x"),
    ("runs/pose/train/args.yaml", "x"),
    ("yolo11l-pose.pt", "weights"),
    ("models/yolo11l-pose.pt", "weights"),
    ("yolo26n.pt", "other"),
    ("portal_server.log", "x"),
    (".portal_tunnel.err.log", "x"),
    ("video_inference/__pycache__/x.pyc", "x"),
)


def _touch(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _old_layout(root: Path) -> None:
    for rel, text in OLD_FILES:
        _touch(root / rel, text)


def test_migration_moves_everything_and_is_idempotent(tmp_path: Path) -> None:
    _old_layout(tmp_path)
    report = migrate.migrate(tmp_path)

    for rel in (
        "data/output/1019v3/session_metrics.csv",
        "data/output/portal_jobs/job1/status.json",
        "data/uploads/job1/camera_a.mp4",
        "data/videos/raw_session.mov",
        "data/compressed/a_rapid.mp4",
        "data/training/bench_cache/x.npz",
        "data/runs/student/weights.pt",
        "data/videos/1019_FULL_SHORT_compressed.mp4",
        "data/runs/pose/train/args.yaml",
        "models/yolo11l-pose.pt",
        "models/yolo26n.pt",
        "logs/portal_server.log",
        "logs/.portal_tunnel.err.log",
    ):
        assert (tmp_path / rel).exists(), rel
    for rel in (
        "video_inference",
        "pose_training",
        "compressed_video",
        "runs",
        "yolo11l-pose.pt",
        "yolo26n.pt",
        "portal_server.log",
    ):
        assert not (tmp_path / rel).exists(), rel
    assert report["conflicts"] == []

    second = migrate.migrate(tmp_path)
    assert second["moved"] == [] and second["conflicts"] == []


def test_migration_never_overwrites_and_keeps_differing_weights(tmp_path: Path) -> None:
    _touch(tmp_path / "video_inference/output/1019v3/report.html", "old")
    _touch(tmp_path / "data/output/1019v3/report.html", "new")
    _touch(tmp_path / "yolo11l-pose.pt", "root version")
    _touch(tmp_path / "models/yolo11l-pose.pt", "models version")

    report = migrate.migrate(tmp_path)

    assert (tmp_path / "data/output/1019v3/report.html").read_text() == "new"
    assert (tmp_path / "video_inference/output/1019v3/report.html").read_text() == "old"
    assert (tmp_path / "yolo11l-pose.pt").exists()
    assert any("report.html" in c for c in report["conflicts"])
    assert any("yolo11l-pose.pt" in c for c in report["conflicts"])


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    _old_layout(tmp_path)
    report = migrate.migrate(tmp_path, dry_run=True)
    assert report["moved"]
    assert (tmp_path / "video_inference/output/1019v3/session_metrics.csv").exists()
    assert not (tmp_path / "data").exists()


def test_conflicted_portal_uploads_not_swallowed_into_data_videos(
    tmp_path: Path,
) -> None:
    _touch(tmp_path / "video_inference/data/portal_uploads/job1/a.mp4", "old")
    _touch(tmp_path / "data/uploads/job1/a.mp4", "new")
    _touch(tmp_path / "video_inference/data/session.mp4", "vid")

    report = migrate.migrate(tmp_path)

    assert (tmp_path / "data/videos/session.mp4").exists()
    assert not (tmp_path / "data/videos/portal_uploads").exists()
    assert (tmp_path / "video_inference/data/portal_uploads/job1/a.mp4").exists()
    assert any("a.mp4" in c for c in report["conflicts"])

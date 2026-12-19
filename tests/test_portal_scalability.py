"""Scalability tests for portal caching, FIFO queueing, lazy zips, and bulk refresh."""

from __future__ import annotations

import io
import json
import os
import shutil
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import portal.app as portal_app
from portal import refresh
from portal.jobs import read_status, write_status
from video_analysis import session_report


@pytest.fixture
def portal_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the portal at isolated temporary directories and clear caches."""
    monkeypatch.setenv("PORTAL_PASSWORD", "test-password")
    monkeypatch.setenv("PORTAL_SECRET_KEY", "test-secret")
    monkeypatch.setattr(portal_app, "JOB_ROOT", tmp_path / "portal_jobs")
    monkeypatch.setattr(portal_app, "UPLOAD_ROOT", tmp_path / "portal_uploads")
    monkeypatch.setattr(portal_app, "OUTPUT_ROOT", tmp_path)
    portal_app.SESSION_TOKENS.clear()
    portal_app.REVOKED_TOKENS.clear()
    portal_app.LOGIN_FAILURES.clear()
    portal_app._FINISHING_JOBS.clear()
    with portal_app._STATUS_CACHE_LOCK:
        portal_app._STATUS_CACHE.clear()
    return tmp_path


@pytest.fixture
def client(portal_env: Path) -> TestClient:
    """Return an authenticated FastAPI test client."""
    test_client = TestClient(portal_app.app)
    test_client.cookies.set("portal_session", portal_app.create_session_token())
    return test_client


def _make_session(
    root: Path,
    session_id: str,
    *,
    coverage: float = 0.9,
    metrics_version: str = "2026-11-20",
    report: bool = True,
) -> Path:
    session_dir = root / session_id
    (session_dir / "camera_a").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "session_id": session_id,
                "camera_id": "camera_a",
                "block": "grocery",
                "coverage_both": coverage,
                "metrics_version": metrics_version,
            }
        ]
    ).to_csv(session_dir / "session_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "session_id": session_id,
                "camera_id": "camera_a",
                "task": "grocery",
                "coverage_both": coverage,
                "metrics_version": metrics_version,
            }
        ]
    ).to_csv(session_dir / "task_metrics.csv", index=False)
    if report:
        (session_dir / "report.html").write_text(
            "<!doctype html><html><body><h1>Report</h1></body></html>",
            encoding="utf-8",
        )
    return session_dir


def _make_complete_job(
    root: Path,
    job_id: str,
    session_id: str,
    *,
    with_zip: bool = False,
) -> Path:
    job_dir = root / "portal_jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {"state": "complete", "message": "Done."}
    if with_zip:
        zp = job_dir / f"{session_id}_results.zip"
        zp.write_bytes(b"PK-cached-zip")
        status["result_zip"] = str(zp)
    write_status(job_dir, status)
    (job_dir / "job_config.json").write_text(
        json.dumps({"session_id": session_id}), encoding="utf-8"
    )
    (job_dir / "session_config.json").write_text("{}", encoding="utf-8")
    (job_dir / "job.log").write_text("", encoding="utf-8")
    return job_dir


# ---------------------------------------------------------------------------
# 1. Prebuilt all_sessions_metrics.csv + ?rebuild=1 + ?all_revisions=1
# ---------------------------------------------------------------------------


def test_all_sessions_csv_serves_prebuilt_without_scanning(
    client: TestClient, portal_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prebuilt = portal_env / "all_sessions_metrics.csv"
    prebuilt.write_text(
        "session_id,camera_id,block,coverage_both\n1011v4,camera_a,grocery,0.95\n",
        encoding="utf-8",
    )

    def fail_if_called(*_a: Any, **_kw: Any) -> pd.DataFrame:
        raise AssertionError("build_all_sessions_table should not run when prebuilt")

    monkeypatch.setattr(session_report, "build_all_sessions_table", fail_if_called)

    response = client.get("/metrics/all_sessions.csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "1011v4,camera_a,grocery,0.95" in response.text


def test_all_sessions_csv_rebuilds_when_missing_or_requested_and_deduplicates(
    client: TestClient, portal_env: Path
) -> None:
    _make_session(portal_env, "1011v3", coverage=0.5)
    _make_session(portal_env, "1011v4", coverage=0.95)
    _make_session(portal_env, "P001c", coverage=0.8)

    # Missing prebuilt -> builds cleanly with latest_only=True.
    first = client.get("/metrics/all_sessions.csv")
    assert first.status_code == 200
    df_first = pd.read_csv(io.StringIO(first.text))
    assert sorted(df_first["session_id"].astype(str)) == ["1011v4", "P001c"]
    assert (portal_env / "all_sessions_metrics.csv").is_file()

    # Overwrite with a stale marker; ?rebuild=1 forces regeneration.
    (portal_env / "all_sessions_metrics.csv").write_text(
        "session_id\nstale\n", encoding="utf-8"
    )
    rebuilt = client.get("/metrics/all_sessions.csv?rebuild=1")
    assert rebuilt.status_code == 200
    df_rebuilt = pd.read_csv(io.StringIO(rebuilt.text))
    assert sorted(df_rebuilt["session_id"].astype(str)) == ["1011v4", "P001c"]


def test_all_sessions_csv_all_revisions_keeps_cached_table_deduplicated(
    client: TestClient, portal_env: Path
) -> None:
    _make_session(portal_env, "1011v3", coverage=0.5)
    _make_session(portal_env, "1011v4", coverage=0.95)

    # Prime the prebuilt latest-only cache.
    default_resp = client.get("/metrics/all_sessions.csv")
    assert sorted(
        pd.read_csv(io.StringIO(default_resp.text))["session_id"].astype(str)
    ) == ["1011v4"]

    # ?all_revisions=1 returns both v3 and v4...
    all_resp = client.get("/metrics/all_sessions.csv?all_revisions=1")
    assert all_resp.status_code == 200
    assert sorted(
        pd.read_csv(io.StringIO(all_resp.text))["session_id"].astype(str)
    ) == ["1011v3", "1011v4"]

    # ...without polluting the cached latest-only file on disk.
    after_resp = client.get("/metrics/all_sessions.csv")
    assert sorted(
        pd.read_csv(io.StringIO(after_resp.text))["session_id"].astype(str)
    ) == ["1011v4"]


# ---------------------------------------------------------------------------
# 2. Mtime-cached JOB_ROOT listing (_STATUS_CACHE)
# ---------------------------------------------------------------------------


def test_status_cache_hits_and_invalidates_on_update_and_delete(
    portal_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = portal_env / "portal_jobs"
    for idx in range(5):
        write_status(
            jobs_root / f"20261121_12000{idx}_S{idx}_aa",
            {"state": "complete", "message": f"Done {idx}"},
        )

    reads: list[str] = []
    real_read = portal_app.read_status

    def counting_read(job_dir: Path) -> dict[str, Any]:
        reads.append(job_dir.name)
        return real_read(job_dir)

    monkeypatch.setattr(portal_app, "read_status", counting_read)

    first_rows = portal_app._job_rows()
    assert len(first_rows) == 5
    assert len(reads) == 5

    # Second listing hits _STATUS_CACHE with zero JSON reads.
    reads.clear()
    second_rows = portal_app._job_rows()
    assert len(second_rows) == 5
    assert reads == []

    # Modifying one job's status.json invalidates only that job.
    changed_dir = jobs_root / "20261121_120002_S2_aa"
    write_status(
        changed_dir, {"state": "failed", "message": "Updated failure message."}
    )
    st = (changed_dir / "status.json").stat()
    os.utime(changed_dir / "status.json", ns=(st.st_atime_ns, st.st_mtime_ns + 10_000))
    third_rows = portal_app._job_rows()
    assert reads == ["20261121_120002_S2_aa"]
    by_id = {row["job_id"]: row for row in third_rows}
    assert by_id["20261121_120002_S2_aa"]["state"] == "failed"

    # Deleting a job directory evicts it from _STATUS_CACHE.
    deleted_dir = jobs_root / "20261121_120000_S0_aa"
    deleted_status = deleted_dir / "status.json"
    assert deleted_status in portal_app._STATUS_CACHE
    shutil.rmtree(deleted_dir)
    fourth_rows = portal_app._job_rows()
    assert len(fourth_rows) == 4
    assert deleted_status not in portal_app._STATUS_CACHE


def test_status_cache_thread_safe_under_concurrent_reads(portal_env: Path) -> None:
    jobs_root = portal_env / "portal_jobs"
    for idx in range(25):
        write_status(
            jobs_root / f"20261121_1200{idx:02d}_S{idx}_bb",
            {"state": "complete", "message": f"Job {idx}"},
        )

    errors: list[BaseException] = []
    counts: list[int] = []

    def worker() -> None:
        try:
            for _ in range(10):
                counts.append(len(portal_app._job_rows()))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert counts == [25] * 60


# ---------------------------------------------------------------------------
# 3. Persistent FIFO Job Queue & Restart Recovery
# ---------------------------------------------------------------------------


def test_fifo_job_queue_strict_order_and_queue_positions(portal_env: Path) -> None:
    jobs_root = portal_env / "portal_jobs"
    job_dirs = [jobs_root / f"job_{i}" for i in range(5)]
    for d in job_dirs:
        write_status(d, {"state": "queued", "message": "Queued."})

    started_0 = threading.Event()
    release_0 = threading.Event()
    order: list[int] = []

    def run_zero() -> None:
        started_0.set()
        release_0.wait(timeout=5)
        order.append(0)

    t0 = threading.Thread(
        target=portal_app._run_with_job_lock, args=(job_dirs[0], run_zero)
    )
    t0.start()
    assert started_0.wait(timeout=5)

    waiter_threads: list[threading.Thread] = []
    for idx in range(1, 5):
        expected_len = idx + 1

        def make_action(i: int) -> Any:
            return lambda: order.append(i)

        t = threading.Thread(
            target=portal_app._run_with_job_lock,
            args=(job_dirs[idx], make_action(idx)),
        )
        t.start()
        waiter_threads.append(t)
        # Wait until this thread has enqueued itself before starting the next
        # so submission order is deterministic.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with portal_app._JOB_QUEUE_COND:
                if len(portal_app._JOB_QUEUE) >= expected_len:
                    break
            time.sleep(0.005)
        assert len(portal_app._JOB_QUEUE) >= expected_len

    # Wait until every queued job has recorded its initial queue_position.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        positions = [
            read_status(job_dirs[i]).get("queue_position") for i in range(1, 5)
        ]
        if positions == [1, 2, 3, 4]:
            break
        time.sleep(0.01)

    assert [read_status(job_dirs[i]).get("queue_position") for i in range(1, 5)] == [
        1,
        2,
        3,
        4,
    ]
    view = portal_app.job_status_view("job_2", job_dirs[2])
    assert view["queue_position"] == 2

    release_0.set()
    t0.join(timeout=5)
    for t in waiter_threads:
        t.join(timeout=5)

    assert order == [0, 1, 2, 3, 4]
    assert not portal_app.JOB_RUN_LOCK.locked()
    assert len(portal_app._JOB_QUEUE) == 0


def test_fifo_queue_continues_after_action_error(portal_env: Path) -> None:
    jobs_root = portal_env / "portal_jobs"
    j1 = jobs_root / "j1"
    j2 = jobs_root / "j2"
    write_status(j1, {"state": "queued", "message": "q"})
    write_status(j2, {"state": "queued", "message": "q"})

    with pytest.raises(RuntimeError, match="boom"):
        portal_app._run_with_job_lock(
            j1, lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        )

    ran: list[str] = []
    portal_app._run_with_job_lock(j2, lambda: ran.append("ok"))
    assert ran == ["ok"]
    assert not portal_app.JOB_RUN_LOCK.locked()


def test_startup_preserves_valid_queued_jobs_and_marks_running_failed(
    portal_env: Path,
) -> None:
    jobs_root = portal_env / "portal_jobs"
    uploads_root = portal_env / "portal_uploads"

    def make_job(
        job_id: str, state: str, *, with_config: bool, phase: int | None = None
    ) -> Path:
        jdir = jobs_root / job_id
        jdir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"state": state, "message": "x"}
        if phase is not None:
            payload["phase"] = phase
        write_status(jdir, payload)
        if with_config:
            (jdir / "job_config.json").write_text(
                json.dumps({"session_id": f"S_{job_id}"}), encoding="utf-8"
            )
        udir = uploads_root / job_id
        udir.mkdir(parents=True, exist_ok=True)
        (udir / "camera_a.mp4").write_bytes(b"video")
        return jdir

    q_p1 = make_job("20261121_000001_q1", "queued", with_config=True, phase=1)
    q_p2 = make_job("20261121_000002_q2", "queued", with_config=True, phase=2)
    q_bad = make_job("20261121_000003_qbad", "queued", with_config=False)
    running = make_job("20261121_000004_run", "running", with_config=True)

    summary = portal_app.tidy_jobs_on_startup()

    assert summary == {"kept": 4, "interrupted": 2, "uploads_removed": 2}
    # Cleanly queued jobs with valid job_config.json survive with uploads intact.
    assert read_status(q_p1)["state"] == "queued"
    assert read_status(q_p2)["state"] == "queued"
    assert (uploads_root / q_p1.name).exists()
    assert (uploads_root / q_p2.name).exists()
    # Queued without config & mid-run jobs are marked failed and uploads pruned.
    assert read_status(q_bad)["state"] == "failed"
    assert read_status(running)["state"] == "failed"
    assert not (uploads_root / q_bad.name).exists()
    assert not (uploads_root / running.name).exists()


def test_reenqueue_queued_jobs_dispatches_phase1_and_phase2_fifo(
    portal_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_root = portal_env / "portal_jobs"
    for jid, phase in (
        ("20261121_000001_a", 1),
        ("20261121_000002_b", 2),
        ("20261121_000003_c", 1),
    ):
        jdir = jobs_root / jid
        jdir.mkdir(parents=True, exist_ok=True)
        write_status(jdir, {"state": "queued", "message": "waiting", "phase": phase})
        (jdir / "job_config.json").write_text(
            json.dumps({"session_id": jid}), encoding="utf-8"
        )

    dispatched: list[tuple[str, str]] = []
    done = threading.Event()

    def fake_p1(job_id: str, _upload_dir: Path, _job_dir: Path) -> None:
        dispatched.append(("phase1", job_id))
        if len(dispatched) == 3:
            done.set()

    def fake_p2(job_id: str, _job_dir: Path) -> None:
        dispatched.append(("phase2", job_id))
        if len(dispatched) == 3:
            done.set()

    monkeypatch.setattr(portal_app, "run_chunked_portal_job", fake_p1)
    monkeypatch.setattr(portal_app, "resume_portal_job_phase2_background", fake_p2)

    recovered = portal_app.reenqueue_queued_jobs()
    assert recovered == [
        "20261121_000001_a",
        "20261121_000002_b",
        "20261121_000003_c",
    ]
    assert done.wait(timeout=5)
    assert dispatched == [
        ("phase1", "20261121_000001_a"),
        ("phase2", "20261121_000002_b"),
        ("phase1", "20261121_000003_c"),
    ]


# ---------------------------------------------------------------------------
# 4. Lazy On-Demand Zip Rebuild on Download + Fast Bulk Refresh
# ---------------------------------------------------------------------------


def test_refresh_job_rebuild_zip_false_removes_stale_zip_and_clears_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    job = _make_complete_job(tmp_path, "j1018", "1018v4", with_zip=True)
    cam = out / "1018v4" / "camera_a"
    cam.mkdir(parents=True)
    (cam / "pose_3d_smooth.csv").write_text("x", encoding="utf-8")

    monkeypatch.setattr(refresh, "run_command_step", lambda *_a, **_kw: None)

    refresh.refresh_job(job, out, repo_root=tmp_path, rebuild_zip=False)

    assert not (job / "1018v4_results.zip").exists()
    status = read_status(job)
    assert status["state"] == "complete"
    assert "result_zip" not in status
    assert not refresh.needs_refresh(job, out)


def test_refresh_outdated_jobs_skips_zips_and_deduplicates_study_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    _make_session(out, "1011v3", coverage=0.4)
    _make_session(out, "1011v4", coverage=0.9)
    for sid in ("1011v3", "1011v4"):
        (out / sid / "camera_a" / "pose_3d_smooth.csv").write_text(
            "x", encoding="utf-8"
        )

    j_v3 = _make_complete_job(
        tmp_path, "20261101_000001_1011v3", "1011v3", with_zip=True
    )
    j_v4 = _make_complete_job(
        tmp_path, "20261102_000001_1011v4", "1011v4", with_zip=True
    )

    monkeypatch.setattr(refresh, "run_command_step", lambda *_a, **_kw: None)

    summary = refresh.refresh_outdated_jobs(tmp_path / "portal_jobs", out, tmp_path)

    assert summary == {"refreshed": 2, "failed": 0}
    # Stale zips are removed rather than rewritten during bulk refresh.
    assert not (j_v3 / "1011v3_results.zip").exists()
    assert not (j_v4 / "1011v4_results.zip").exists()
    assert "result_zip" not in read_status(j_v4)
    # Study tables are rebuilt with latest_only=True (only 1011v4 kept).
    all_df = pd.read_csv(out / "all_sessions_metrics.csv")
    task_df = pd.read_csv(out / "all_sessions_task_metrics.csv")
    assert sorted(all_df["session_id"].astype(str)) == ["1011v4"]
    assert sorted(task_df["session_id"].astype(str)) == ["1011v4"]


def test_job_download_lazily_builds_and_caches_missing_zip(
    client: TestClient, portal_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_session(portal_env, "1050v4")
    job_dir = _make_complete_job(portal_env, "j1050", "1050v4", with_zip=False)
    assert not (job_dir / "1050v4_results.zip").exists()

    # Job page still offers the download button for a refreshed complete job.
    detail = client.get("/jobs/j1050")
    assert detail.status_code == 200
    assert 'href="/jobs/j1050/download"' in detail.text

    # First download transparently builds & caches the zip on disk.
    resp = client.get("/jobs/j1050/download")
    assert resp.status_code == 200
    cached_zip = job_dir / "1050v4_results.zip"
    assert cached_zip.is_file()
    assert Path(read_status(job_dir)["result_zip"]) == cached_zip
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        assert "1050v4/session_metrics.csv" in zf.namelist()

    # Second download serves the cached zip without rebuilding.
    monkeypatch.setattr(
        portal_app,
        "bundle_result_zip",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("should serve cached zip")
        ),
    )
    resp2 = client.get("/jobs/j1050/download")
    assert resp2.status_code == 200
    assert resp2.content == resp.content


def test_session_download_lazily_builds_missing_zip_and_links_home_and_report(
    client: TestClient, portal_env: Path
) -> None:
    _make_session(portal_env, "1060v4")
    job_dir = _make_complete_job(portal_env, "j1060", "1060v4", with_zip=False)

    assert 'href="/sessions/1060v4/download"' in client.get("/").text
    assert (
        'href="/sessions/1060v4/download"'
        in client.get("/sessions/1060v4/files/report.html").text
    )

    resp = client.get("/sessions/1060v4/download")
    assert resp.status_code == 200
    assert (job_dir / "1060v4_results.zip").is_file()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        assert "1060v4/session_metrics.csv" in zf.namelist()


# ---------------------------------------------------------------------------
# 5. suspected_intrusions passed to annotate.html + session_report latest_only
# ---------------------------------------------------------------------------


def test_load_suspected_intrusions_handles_valid_missing_and_corrupt(
    tmp_path: Path,
) -> None:
    assert portal_app._load_suspected_intrusions(tmp_path) == []

    (tmp_path / "suspected_intrusions.json").write_text("{corrupt", encoding="utf-8")
    assert portal_app._load_suspected_intrusions(tmp_path) == []

    (tmp_path / "suspected_intrusions.json").write_text(
        '{"not": "list"}', encoding="utf-8"
    )
    assert portal_app._load_suspected_intrusions(tmp_path) == []

    items = [{"camera_id": "camera_a", "start_s": 12.0, "end_s": 24.5}]
    (tmp_path / "suspected_intrusions.json").write_text(
        json.dumps(items), encoding="utf-8"
    )
    assert portal_app._load_suspected_intrusions(tmp_path) == items


def test_annotate_job_passes_suspected_intrusions_to_template(
    client: TestClient, portal_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_dir = portal_env / "portal_jobs" / "j_ann"
    cam_dir = job_dir / "anchors" / "camera_a"
    cam_dir.mkdir(parents=True)
    (cam_dir / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "anchor_idx": 0,
                    "frame_idx": 10,
                    "timestamp_s": 2.0,
                    "image_filename": "anchor_000.jpg",
                    "tracks": [
                        {
                            "track_id": 1,
                            "color_bgr": [0, 0, 255],
                            "bbox_xyxy": [1, 2, 3, 4],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    intrusions = [{"camera_id": "camera_a", "start_s": 30.0, "end_s": 42.0}]
    (job_dir / "suspected_intrusions.json").write_text(
        json.dumps(intrusions), encoding="utf-8"
    )

    captured: dict[str, Any] = {}
    real_render = portal_app._render_page

    def spy_render(template_name: str, title: str, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return real_render(template_name, title, **kwargs)

    monkeypatch.setattr(portal_app, "_render_page", spy_render)

    resp = client.get("/jobs/j_ann/annotate")
    assert resp.status_code == 200
    assert captured["suspected_intrusions"] == intrusions


def test_write_all_sessions_tables_default_and_latest_only(tmp_path: Path) -> None:
    _make_session(tmp_path, "1011v3", coverage=0.4)
    _make_session(tmp_path, "1011v4", coverage=0.9)
    _make_session(tmp_path, "P002c", coverage=0.8)

    all_df, all_tasks = session_report.write_all_sessions_tables(tmp_path)
    assert sorted(all_df["session_id"].astype(str)) == ["1011v3", "1011v4", "P002c"]
    assert sorted(all_tasks["session_id"].astype(str)) == ["1011v3", "1011v4", "P002c"]

    dedup_df, dedup_tasks = session_report.write_all_sessions_tables(
        tmp_path, latest_only=True
    )
    assert sorted(dedup_df["session_id"].astype(str)) == ["1011v4", "P002c"]
    assert sorted(dedup_tasks["session_id"].astype(str)) == ["1011v4", "P002c"]

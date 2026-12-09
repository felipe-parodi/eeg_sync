"""Downloading a session's results zip from the job page, home page and report.

Regression: ``status.json`` stores the zip's absolute path. Moving the data
folder (src/ layout, single ``data/`` folder) left every stored path stale, so
the job page hid "Download results zip" and the download route returned 404,
even though recalculation had rebuilt each zip inside its job folder. The zip
is now found from where the job folder is today.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import portal.app as portal_app
from portal import refresh
from portal.jobs import read_status, result_zip_path, write_status

OLD_LAYOUT = "C:/old/layout/video_inference/output/portal_jobs"


@pytest.fixture
def portal_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the portal at temporary folders and configure its secrets.

    Args:
        tmp_path: Pytest temporary directory used as OUTPUT_ROOT.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        The temporary output root.
    """
    monkeypatch.setenv("PORTAL_PASSWORD", "test-password")
    monkeypatch.setenv("PORTAL_SECRET_KEY", "test-secret")
    monkeypatch.setattr(portal_app, "JOB_ROOT", tmp_path / "portal_jobs")
    monkeypatch.setattr(portal_app, "UPLOAD_ROOT", tmp_path / "portal_uploads")
    monkeypatch.setattr(portal_app, "OUTPUT_ROOT", tmp_path)
    portal_app.SESSION_TOKENS.clear()
    portal_app.LOGIN_FAILURES.clear()
    return tmp_path


@pytest.fixture
def client(portal_env: Path) -> TestClient:
    """Return a logged-in test client.

    Args:
        portal_env: Temporary portal folders.

    Returns:
        A ``TestClient`` carrying a valid ``portal_session`` cookie.
    """
    test_client = TestClient(portal_app.app)
    test_client.cookies.set("portal_session", portal_app.create_session_token())
    return test_client


def _job(
    root: Path,
    job_id: str,
    session_id: str,
    state: str = "complete",
    zip_bytes: bytes | None = b"PK-zip-content",
    stale_path: bool = True,
) -> Path:
    """Create a job folder whose status stores an old-layout zip path.

    Args:
        root: Output root (jobs live in ``root/portal_jobs``).
        job_id: Job folder name.
        session_id: Session the job processed.
        state: Job state.
        zip_bytes: Contents of the results zip, or None for no zip.
        stale_path: Store the zip path from the old folder layout.

    Returns:
        The job folder.
    """
    job_dir = root / "portal_jobs" / job_id
    job_dir.mkdir(parents=True)
    zip_name = f"{session_id}_results.zip"
    status: dict[str, object] = {"state": state, "message": "Done."}
    if stale_path:
        status["result_zip"] = f"{OLD_LAYOUT}/{job_id}/{zip_name}"
    write_status(job_dir, status)
    (job_dir / "job_config.json").write_text(
        json.dumps({"session_id": session_id}), encoding="utf-8"
    )
    if zip_bytes is not None:
        (job_dir / zip_name).write_bytes(zip_bytes)
    return job_dir


def _session(root: Path, session_id: str, report: bool = True) -> Path:
    """Create a processed session folder (metrics table and report).

    Args:
        root: Output root.
        session_id: Session folder name.
        report: Also write a ``report.html``.

    Returns:
        The session folder.
    """
    session = root / session_id
    (session / "camera_a").mkdir(parents=True)
    pd.DataFrame({"block": ["b1"], "coverage_both": [0.9]}).to_csv(
        session / "session_metrics.csv", index=False
    )
    if report:
        (session / "report.html").write_text(
            "<!doctype html><html><head><title>r</title></head>"
            '<body class="r"><h1>Session report</h1></body></html>',
            encoding="utf-8",
        )
    return session


# --- finding the zip --------------------------------------------------------


def test_result_zip_found_in_job_folder_when_stored_path_is_stale(
    tmp_path: Path,
) -> None:
    job = _job(tmp_path, "20261121_163407_1011v4_cf", "1011v4")

    assert not Path(read_status(job)["result_zip"]).exists()
    assert result_zip_path(job) == job / "1011v4_results.zip"


def test_result_zip_found_from_session_id_without_stored_path(
    tmp_path: Path,
) -> None:
    job = _job(tmp_path, "j1", "1012v4", stale_path=False)

    assert result_zip_path(job) == job / "1012v4_results.zip"


def test_result_zip_found_from_windows_style_stored_path(tmp_path: Path) -> None:
    job = _job(tmp_path, "j1", "1013v4", stale_path=False)
    (job / "job_config.json").unlink()
    write_status(
        job,
        {
            "state": "complete",
            "result_zip": r"C:\old\portal_jobs\j1\1013v4_results.zip",
        },
    )

    assert result_zip_path(job) == job / "1013v4_results.zip"


def test_result_zip_none_when_missing(tmp_path: Path) -> None:
    job = _job(tmp_path, "j1", "1014v4", zip_bytes=None)

    assert result_zip_path(job) is None


def test_result_zip_never_served_from_outside_the_job_folder(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "elsewhere.zip"
    outside.write_bytes(b"secret")
    job = _job(tmp_path, "j1", "1015v4", zip_bytes=None, stale_path=False)
    write_status(job, {"state": "complete", "result_zip": str(outside)})

    assert result_zip_path(job) is None


# --- job page ---------------------------------------------------------------


def test_job_page_offers_download_with_stale_stored_path(client: TestClient) -> None:
    root = portal_app.OUTPUT_ROOT
    _job(root, "j1011", "1011v4", zip_bytes=b"x" * 2_500_000)

    text = client.get("/jobs/j1011").text

    assert 'href="/jobs/j1011/download"' in text
    assert "Download results zip" in text
    assert "2.5 MB" in text


def test_job_download_serves_zip_with_stale_stored_path(client: TestClient) -> None:
    _job(portal_app.OUTPUT_ROOT, "j1011", "1011v4")

    response = client.get("/jobs/j1011/download")

    assert response.status_code == 200
    assert response.content == b"PK-zip-content"
    assert "1011v4_results.zip" in response.headers["content-disposition"]


def test_job_download_404_without_zip(client: TestClient) -> None:
    _job(portal_app.OUTPUT_ROOT, "j1", "1011v4", zip_bytes=None)

    assert client.get("/jobs/j1/download").status_code == 404
    assert "Download results zip" not in client.get("/jobs/j1").text


# --- session download -------------------------------------------------------


def test_session_download_serves_newest_finished_job(client: TestClient) -> None:
    root = portal_app.OUTPUT_ROOT
    _session(root, "1016v4")
    _job(root, "20261101_000000_1016v4_a", "1016v4", zip_bytes=b"old run")
    _job(root, "20261121_000000_1016v4_b", "1016v4", zip_bytes=b"new run")
    _job(root, "20261125_000000_other_c", "other", zip_bytes=b"other session")

    response = client.get("/sessions/1016v4/download")

    assert response.status_code == 200
    assert response.content == b"new run"
    assert "1016v4_results.zip" in response.headers["content-disposition"]


def test_session_download_404_when_newest_run_did_not_finish(
    client: TestClient,
) -> None:
    # A later run that failed (or is still running) replaced the earlier
    # results, so the older zip no longer matches the session folder.
    root = portal_app.OUTPUT_ROOT
    _session(root, "1017v4")
    _job(root, "20261101_000000_1017v4_a", "1017v4", zip_bytes=b"old run")
    _job(root, "20261121_000000_1017v4_b", "1017v4", state="failed", zip_bytes=None)

    assert client.get("/sessions/1017v4/download").status_code == 404


def test_session_download_404_for_unknown_session(client: TestClient) -> None:
    assert client.get("/sessions/nope/download").status_code == 404


def test_session_download_requires_login(portal_env: Path) -> None:
    _session(portal_env, "1018v4")
    _job(portal_env, "j1", "1018v4")
    anonymous = TestClient(portal_app.app)

    response = anonymous.get("/sessions/1018v4/download", follow_redirects=False)

    assert response.status_code in (303, 401)


# --- home page --------------------------------------------------------------


def test_home_page_links_each_session_zip(client: TestClient) -> None:
    root = portal_app.OUTPUT_ROOT
    _session(root, "1019v4")
    _session(root, "1020v4")
    _job(root, "j1019", "1019v4", zip_bytes=b"x" * 3_000_000)

    text = client.get("/").text

    assert 'href="/sessions/1019v4/download"' in text
    assert "3.0 MB" in text
    assert 'href="/sessions/1020v4/download"' not in text


# --- report page ------------------------------------------------------------


def test_report_served_by_portal_has_download_bar(client: TestClient) -> None:
    root = portal_app.OUTPUT_ROOT
    session = _session(root, "1011v4")
    _job(root, "j1011", "1011v4", zip_bytes=b"x" * 1_200_000)
    on_disk = (session / "report.html").read_text(encoding="utf-8")

    response = client.get("/sessions/1011v4/files/report.html")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    text = response.text
    assert 'href="/sessions/1011v4/download"' in text
    assert "1.2 MB" in text
    assert 'href="/"' in text
    # The bar sits at the top of the body, before the report's own content.
    assert text.index("portal-bar") < text.index("<h1>Session report</h1>")
    # The file in the session folder (and so in the zip) stays as written.
    assert (session / "report.html").read_text(encoding="utf-8") == on_disk
    assert "portal-bar" not in on_disk


def test_report_bar_without_zip_still_links_home(client: TestClient) -> None:
    _session(portal_app.OUTPUT_ROOT, "1012v4")

    text = client.get("/sessions/1012v4/files/report.html").text

    assert "portal-bar" in text
    assert "/sessions/1012v4/download" not in text


def test_other_session_files_are_served_unchanged(client: TestClient) -> None:
    session = _session(portal_app.OUTPUT_ROOT, "1013v4")
    (session / "camera_a" / "note.html").write_text("<body>x</body>", "utf-8")

    text = client.get("/sessions/1013v4/files/camera_a/note.html").text

    assert text == "<body>x</body>"


# --- recalculation keeps status in step -------------------------------------


def test_refresh_job_records_rebuilt_zip_in_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    job = _job(tmp_path, "j1018", "1018v4", zip_bytes=None)
    (job / "session_config.json").write_text("{}", "utf-8")
    (job / "job.log").write_text("", "utf-8")
    cam = out / "1018v4" / "camera_a"
    cam.mkdir(parents=True)
    (cam / "pose_3d_smooth.csv").write_text("x", "utf-8")
    monkeypatch.setattr(refresh, "run_command_step", lambda step, cwd, log_path: None)

    refresh.refresh_job(job, out, repo_root=tmp_path)

    status = read_status(job)
    assert Path(status["result_zip"]) == job / "1018v4_results.zip"
    assert Path(status["result_zip"]).exists()
    assert status["state"] == "complete"
    assert status["message"] == "Done."

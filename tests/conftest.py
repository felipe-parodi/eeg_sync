"""Shared pytest fixtures for the eeg_sync test suite."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import portal.app as portal_app

EVIL = "<script>alert(1)</script>"
EVIL_ESCAPED = "&lt;script&gt;alert(1)&lt;/script&gt;"


def csrf_token_for(client: TestClient) -> str:
    """Return the CSRF token tied to a logged-in TestClient's session cookie."""
    return portal_app.csrf_token_for_session(client.cookies["portal_session"])


def csrf_headers_for(client: TestClient) -> dict[str, str]:
    """Return an ``X-CSRF-Token`` header dict for a logged-in TestClient."""
    return {"X-CSRF-Token": csrf_token_for(client)}


def make_fake_ffprobe(duration_s: float) -> Callable[..., subprocess.CompletedProcess]:
    """Return a ``subprocess.run`` stand-in answering ffprobe video/duration calls."""

    def fake_run(command: list[str], **_: Any) -> subprocess.CompletedProcess:
        if "format=duration" in command:
            stdout = json.dumps({"format": {"duration": str(duration_s)}})
        else:
            stdout = json.dumps({"streams": [{"codec_type": "video"}]})
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    return fake_run


@pytest.fixture
def portal_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point portal globals at temporary directories and configure test secrets."""
    monkeypatch.setenv("PORTAL_PASSWORD", "test-password")
    monkeypatch.setenv("PORTAL_SECRET_KEY", "test-secret")
    monkeypatch.setattr(portal_app, "JOB_ROOT", tmp_path / "portal_jobs")
    monkeypatch.setattr(portal_app, "UPLOAD_ROOT", tmp_path / "portal_uploads")
    monkeypatch.setattr(portal_app, "OUTPUT_ROOT", tmp_path)
    portal_app.SESSION_TOKENS.clear()
    portal_app.LOGIN_FAILURES.clear()
    return tmp_path


@pytest.fixture
def portal_client(portal_env: Path) -> TestClient:
    """Return a logged-in portal ``TestClient`` (lifespan not invoked)."""
    test_client = TestClient(portal_app.app)
    test_client.cookies.set("portal_session", portal_app.create_session_token())
    return test_client


@pytest.fixture
def client(portal_client: TestClient) -> TestClient:
    """Alias for ``portal_client`` used across portal route tests."""
    return portal_client


@pytest.fixture
def anon_client(portal_env: Path) -> TestClient:
    """Return an unauthenticated portal ``TestClient``."""
    return TestClient(portal_app.app)


@pytest.fixture
def csrf_headers(portal_client: TestClient) -> dict[str, str]:
    """Return CSRF headers matching ``portal_client`` / ``client``."""
    return csrf_headers_for(portal_client)


@pytest.fixture
def no_background_job(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace ``portal_app.run_chunked_portal_job`` with a recorder list."""
    queued: list[str] = []
    monkeypatch.setattr(
        portal_app,
        "run_chunked_portal_job",
        lambda job_id, _upload_dir, _job_dir: queued.append(job_id),
    )
    return queued

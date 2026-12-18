"""Regression tests for PR B: portal hardening, reliability, and lossless speedups."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import portal.app as portal_app
import portal.jobs as portal_jobs
from portal import refresh
from portal.jobs import (
    CommandStep,
    PortalJobConfig,
    SessionBlock,
    make_result_zip,
    mark_chunk_received,
    read_status,
    run_steps,
    write_status,
)


@pytest.fixture
def portal_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated portal roots and secrets."""
    monkeypatch.setenv("PORTAL_PASSWORD", "test-password")
    monkeypatch.setenv("PORTAL_SECRET_KEY", "test-secret-key")
    monkeypatch.setattr(portal_app, "JOB_ROOT", tmp_path / "portal_jobs")
    monkeypatch.setattr(portal_app, "UPLOAD_ROOT", tmp_path / "portal_uploads")
    monkeypatch.setattr(portal_app, "OUTPUT_ROOT", tmp_path)
    portal_app.SESSION_TOKENS.clear()
    portal_app.REVOKED_TOKENS.clear()
    portal_app.LOGIN_FAILURES.clear()
    portal_app._FINISHING_JOBS.clear()
    return tmp_path


@pytest.fixture
def client(portal_env: Path) -> TestClient:
    test_client = TestClient(portal_app.app)
    test_client.cookies.set("portal_session", portal_app.create_session_token())
    return test_client


def _csrf_headers(client: TestClient) -> dict[str, str]:
    token = portal_app.csrf_token_for_session(client.cookies["portal_session"])
    return {"X-CSRF-Token": token}


def _init_form(session_id: str = "S001", **extra: str) -> dict[str, str]:
    form = {
        "session_id": session_id,
        "video_a_name": "a.mp4",
        "video_a_size": "1000",
        "blocks_text_a": "grocery,1:00,5:00",
        "exclusions_text_a": "",
    }
    form.update(extra)
    return form


# ---------------------------------------------------------------------------
# 1. Auth, restart survival, 401 API handling, login error feedback
# ---------------------------------------------------------------------------


def test_stateless_hmac_cookie_survives_restart_with_same_csrf(
    portal_env: Path,
) -> None:
    token = portal_app.create_session_token()
    csrf_before = portal_app.csrf_token_for_session(token)

    # Simulate an auto-restart wiping in-memory RAM sessions.
    portal_app.SESSION_TOKENS.clear()

    assert portal_app.validate_session_token(token) is True
    assert portal_app.csrf_token_for_session(token) == csrf_before

    # Tampered token or wrong secret is rejected.
    assert (
        portal_app.validate_session_token(
            token[:-1] + ("0" if token[-1] != "0" else "1")
        )
        is False
    )


def test_logout_revokes_stateless_cookie(client: TestClient, portal_env: Path) -> None:
    token = client.cookies["portal_session"]
    csrf = portal_app.csrf_token_for_session(token)

    res = client.post("/logout", headers={"x-csrf-token": csrf}, follow_redirects=False)
    assert res.status_code == 303
    assert portal_app.validate_session_token(token) is False


def test_expired_stateless_cookie_is_rejected(
    portal_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PORTAL_SESSION_TTL_SECONDS", "-5")
    token = portal_app.create_session_token()
    portal_app.SESSION_TOKENS.clear()
    assert portal_app.validate_session_token(token) is False


@pytest.mark.parametrize(
    ("method", "path", "headers"),
    [
        ("POST", "/jobs/j1/annotations", {}),
        ("POST", "/jobs/j1/gaze-labels", {}),
        ("GET", "/jobs/j1/status.json", {}),
        ("GET", "/sessions/S1/exists", {}),
        ("POST", "/uploads/j1/abort", {}),
        ("GET", "/", {"Accept": "application/json"}),
        ("POST", "/logout", {"X-CSRF-Token": "abc"}),
    ],
)
def test_api_and_ajax_routes_return_401_without_auth(
    portal_env: Path, method: str, path: str, headers: dict[str, str]
) -> None:
    anon = TestClient(portal_app.app)
    response = anon.request(method, path, headers=headers, follow_redirects=False)
    assert response.status_code == 401


def test_wrong_password_redirects_with_error_and_renders_inline_message(
    portal_env: Path,
) -> None:
    anon = TestClient(portal_app.app)
    res = anon.post("/login", data={"password": "wrong"}, follow_redirects=False)
    assert res.status_code == 303
    assert res.headers["location"] == "/login?error=1"

    page = anon.get("/login?error=1")
    assert page.status_code == 200
    assert "Incorrect password" in page.text


def test_js_clients_check_redirected_and_send_json_accept() -> None:
    static_dir = Path(portal_app.__file__).parent / "static"
    for name in ("annotate.js", "gaze_label.js", "job.js"):
        src = (static_dir / name).read_text(encoding="utf-8")
        assert "application/json" in src, name
        assert "res.redirected" in src, name
        assert "401" in src, name


# ---------------------------------------------------------------------------
# 2. Upload abort, staleness, state guards, refresh dedup, security headers
# ---------------------------------------------------------------------------


def test_upload_abort_frees_session_and_removes_partial_files(
    client: TestClient, portal_env: Path
) -> None:
    init = client.post(
        "/uploads/init", data=_init_form("S010"), headers=_csrf_headers(client)
    )
    assert init.status_code == 200
    job_id = init.json()["job_id"]
    chunk = client.post(
        f"/uploads/{job_id}/chunk",
        data={"camera_id": "camera_a", "chunk_index": "0", "total_chunks": "1"},
        files={"chunk": ("a.mp4", b"x" * 1000, "video/mp4")},
        headers=_csrf_headers(client),
    )
    assert chunk.status_code == 200
    assert (portal_env / "portal_uploads" / job_id).exists()

    abort = client.post(f"/uploads/{job_id}/abort", headers=_csrf_headers(client))
    assert abort.status_code == 200
    assert abort.json()["aborted"] is True
    assert not (portal_env / "portal_uploads" / job_id).exists()
    assert read_status(portal_env / "portal_jobs" / job_id)["state"] == "failed"

    # Subsequent chunk or finish on aborted upload returns 409.
    late_chunk = client.post(
        f"/uploads/{job_id}/chunk",
        data={"camera_id": "camera_a", "chunk_index": "0", "total_chunks": "1"},
        files={"chunk": ("a.mp4", b"x" * 1000, "video/mp4")},
        headers=_csrf_headers(client),
    )
    assert late_chunk.status_code == 409
    late_finish = client.post(
        f"/uploads/{job_id}/finish", headers=_csrf_headers(client)
    )
    assert late_finish.status_code == 409

    # Session ID is immediately free for a new upload!
    retry = client.post(
        "/uploads/init", data=_init_form("S010"), headers=_csrf_headers(client)
    )
    assert retry.status_code == 200


def test_duplicate_finish_returns_409_and_queues_once(
    client: TestClient, portal_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued: list[str] = []
    monkeypatch.setattr(
        portal_app,
        "run_chunked_portal_job",
        lambda jid, _u, _j: queued.append(jid),
    )

    def fake_ffprobe(command: list[str], **_: Any) -> subprocess.CompletedProcess:
        stdout = (
            json.dumps({"format": {"duration": "600.0"}})
            if "format=duration" in command
            else json.dumps({"streams": [{"codec_type": "video"}]})
        )
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(portal_jobs.subprocess, "run", fake_ffprobe)

    init = client.post(
        "/uploads/init", data=_init_form("S011"), headers=_csrf_headers(client)
    )
    job_id = init.json()["job_id"]
    client.post(
        f"/uploads/{job_id}/chunk",
        data={"camera_id": "camera_a", "chunk_index": "0", "total_chunks": "1"},
        files={"chunk": ("a.mp4", b"x" * 1000, "video/mp4")},
        headers=_csrf_headers(client),
    )
    first = client.post(f"/uploads/{job_id}/finish", headers=_csrf_headers(client))
    second = client.post(f"/uploads/{job_id}/finish", headers=_csrf_headers(client))

    assert first.status_code == 200
    assert second.status_code == 409
    assert queued == [job_id]


def test_chunk_mtime_protects_long_upload_and_unblocks_stale_upload(
    client: TestClient, portal_env: Path
) -> None:
    init = client.post(
        "/uploads/init", data=_init_form("S012"), headers=_csrf_headers(client)
    )
    job_id = init.json()["job_id"]
    job_dir = portal_env / "portal_jobs" / job_id
    upload_dir = portal_env / "portal_uploads" / job_id

    # Age status.json past STALE_UPLOAD_S, but add a fresh chunk receipt:
    # active upload > 30 min must NOT be treated as idle or unblocked.
    old = time.time() - 2 * portal_app.STALE_UPLOAD_S
    os.utime(job_dir / "status.json", (old, old))
    receipt = mark_chunk_received(upload_dir, "camera_a", 0, 1000)

    assert portal_app.portal_is_idle() is False
    assert portal_app._active_job_for_session("S012") == job_id

    # Once the chunk receipt ALSO ages past STALE_UPLOAD_S, it is stale:
    # portal is idle AND session ID is no longer deadlocked with 409.
    os.utime(receipt, (old, old))
    assert portal_app.portal_is_idle() is True
    assert portal_app._active_job_for_session("S012") is None


def test_refresh_deduplicates_to_newest_job_refreshes_gaze_and_rebuilds_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_root = tmp_path / "jobs"
    output_root = tmp_path / "out"

    def make_job(job_id: str, session_id: str, up_to_date: bool = False) -> Path:
        jdir = job_root / job_id
        jdir.mkdir(parents=True)
        write_status(jdir, {"state": "complete"})
        (jdir / "job_config.json").write_text(
            json.dumps({"session_id": session_id}), encoding="utf-8"
        )
        (jdir / "session_config.json").write_text("{}", encoding="utf-8")
        (jdir / "job.log").write_text("", encoding="utf-8")
        if up_to_date:
            refresh.write_marker(jdir)
        cam_dir = output_root / session_id / "camera_a"
        cam_dir.mkdir(parents=True, exist_ok=True)
        (cam_dir / "pose_3d_smooth.csv").write_text("x", encoding="utf-8")
        (cam_dir / "tracks_2d_smooth.csv").write_text("x", encoding="utf-8")
        (cam_dir / "gaze_heatmap.csv").write_text("x", encoding="utf-8")
        return jdir

    # Session A: old outdated job + newer up-to-date replacement -> old job MUST be skipped!
    old_a = make_job("20261101_000000_A_1", "A", up_to_date=False)
    make_job("20261120_000000_A_2", "A", up_to_date=True)
    # Session B: old outdated job + newer outdated replacement -> only newer runs!
    old_b = make_job("20261101_000000_B_1", "B", up_to_date=False)
    new_b = make_job("20261120_000000_B_2", "B", up_to_date=False)

    ran_steps: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        refresh,
        "run_command_step",
        lambda step, cwd, log_path: ran_steps.append((step.name, list(step.argv))),
    )
    study_rebuilds: list[Path] = []
    monkeypatch.setattr(
        "video_analysis.session_report.write_all_sessions_tables",
        lambda root: study_rebuilds.append(Path(root))
        or (pd.DataFrame(), pd.DataFrame()),
    )

    summary = refresh.refresh_outdated_jobs(job_root, output_root, tmp_path)

    assert summary == {"refreshed": 1, "failed": 0}
    assert not (old_a / refresh.MARKER_NAME).exists()
    assert not (old_b / refresh.MARKER_NAME).exists()
    assert (new_b / refresh.MARKER_NAME).exists()
    step_names = [name for name, _ in ran_steps]
    assert "gaze synchrony camera_a" in step_names
    assert "gaze metrics camera_a" in step_names
    assert "gaze dashboard camera_a" in step_names
    # Per-job session report omits --all-sessions-root; rebuilt atomically once at end.
    report_argv = dict(ran_steps)["session report"]
    assert "--all-sessions-root" not in report_argv
    assert study_rebuilds == [output_root]


def test_read_status_handles_corrupt_json_gracefully(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "status.json").write_text("{truncated", encoding="utf-8")

    status = read_status(job_dir)
    assert status["state"] == "unknown"


def test_zero_anchor_job_fails_cleanly_instead_of_deadlocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_a = tmp_path / "a.mp4"
    video_a.write_bytes(b"small-video")
    cfg = PortalJobConfig(
        job_id="job-zero",
        session_id="S000",
        video_a=video_a,
        video_b=None,
        job_dir=tmp_path / "job-zero",
        output_root=tmp_path / "out",
        session_config_path=tmp_path / "job-zero" / "session_config.json",
        blocks=[SessionBlock(name="grocery", start_s=0.0, end_s=60.0)],
    )
    compressed_dir = tmp_path / "compressed"
    monkeypatch.setattr(portal_jobs, "COMPRESSED_DIR", compressed_dir)
    (compressed_dir / cfg.job_id).mkdir(parents=True)
    (compressed_dir / cfg.job_id / "camera_a_rapid.mp4").write_bytes(b"tmp")
    monkeypatch.setattr(portal_jobs, "run_command_step", lambda *a, **kw: None)
    monkeypatch.setattr(
        portal_jobs,
        "extract_job_anchor_frames",
        lambda config: {"camera_a": {"count": 0, "dir": str(config.job_dir)}},
    )

    with pytest.raises(
        ValueError, match="No frames with both the parent and the child"
    ):
        portal_jobs.run_portal_job(cfg, tmp_path)

    status = read_status(cfg.job_dir)
    assert status["state"] == "failed"
    assert "No frames with both the parent and the child" in status["message"]
    # Temporary compressed directory is cleaned up after Phase 1.
    assert not (compressed_dir / cfg.job_id).exists()


@pytest.mark.parametrize(
    "path",
    [
        "/jobs/!!!",
        "/jobs/!!!/status.json",
        "/jobs/!!!/download",
        "/jobs/!!!/log",
        "/jobs/!!!/annotate",
        "/jobs/!!!/anchors/camera_a/a.jpg",
    ],
)
def test_invalid_slug_returns_404_not_500(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 404


def test_cf_connecting_ip_isolates_login_rate_limits(portal_env: Path) -> None:
    # Behind Cloudflare Quick Tunnel, uvicorn sees loopback (127.0.0.1).
    anon = TestClient(portal_app.app, client=("127.0.0.1", 50000))
    for _ in range(portal_app.LOGIN_RATE_LIMIT_ATTEMPTS):
        res = anon.post(
            "/login",
            data={"password": "bad"},
            headers={"CF-Connecting-IP": "198.51.100.1"},
            follow_redirects=False,
        )
        assert res.status_code == 303

    # Attacker IP is rate-limited (429)...
    blocked = anon.post(
        "/login",
        data={"password": "bad"},
        headers={"CF-Connecting-IP": "198.51.100.1"},
        follow_redirects=False,
    )
    assert blocked.status_code == 429

    # ...while another colleague behind the same 127.0.0.1 tunnel can still log in!
    colleague = anon.post(
        "/login",
        data={"password": "test-password"},
        headers={"CF-Connecting-IP": "203.0.113.42"},
        follow_redirects=False,
    )
    assert colleague.status_code == 303
    assert colleague.headers["location"] == "/"

    # Non-loopback clients cannot spoof CF-Connecting-IP.
    remote = TestClient(portal_app.app, client=("192.0.2.5", 50000))
    for i in range(portal_app.LOGIN_RATE_LIMIT_ATTEMPTS):
        remote.post(
            "/login",
            data={"password": "bad"},
            headers={"CF-Connecting-IP": f"198.51.100.{10 + i}"},
            follow_redirects=False,
        )
    assert (
        remote.post(
            "/login",
            data={"password": "bad"},
            headers={"CF-Connecting-IP": "198.51.100.99"},
            follow_redirects=False,
        ).status_code
        == 429
    )


def test_security_headers_are_set_on_responses(portal_env: Path) -> None:
    res = TestClient(portal_app.app).get("/login")
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "same-origin"


# ---------------------------------------------------------------------------
# 3. Lossless compute & I/O speedups (verified parity)
# ---------------------------------------------------------------------------


def test_resolve_device_and_ultralytics_support_indexed_cuda() -> None:
    from video_inference.device import resolve_device, resolve_inference_mode
    from video_inference.ultralytics_runner import _resolve_ultralytics_device

    assert resolve_device("cuda:1", cuda_available_fn=lambda: True) == "cuda:1"
    assert resolve_inference_mode("cuda:1", "auto") == "full"
    with pytest.raises(RuntimeError, match="CUDA requested"):
        resolve_device("cuda:1", cuda_available_fn=lambda: False)

    import video_inference.ultralytics_runner as ur

    orig = ur.resolve_device
    try:
        ur.resolve_device = lambda pref: resolve_device(
            pref, cuda_available_fn=lambda: True
        )
        assert _resolve_ultralytics_device("cuda:0") == "0"
        assert _resolve_ultralytics_device("cuda:1") == "1"
    finally:
        ur.resolve_device = orig


def test_pipeline_parallel_cameras_pins_dual_gpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from video_inference import pipeline as pipeline_module
    from video_inference.pipeline import (
        CameraPipelineSummary,
        PipelineConfig,
        run_pipeline,
    )

    video_a = tmp_path / "a.mp4"
    video_b = tmp_path / "b.mp4"
    video_a.write_text("a", encoding="utf-8")
    video_b.write_text("b", encoding="utf-8")
    cfg = PipelineConfig(
        video_a=str(video_a),
        video_b=str(video_b),
        output_dir=str(tmp_path / "out"),
        device="cuda",
        dry_run=True,
        parallel_cameras=True,
    )
    seen_devices: dict[str, str] = {}

    def fake_cam(camera_id, source_video, session_dir, config):
        seen_devices[camera_id] = config.device
        return CameraPipelineSummary(
            camera_id=camera_id,
            source_video=source_video,
            compressed_video="",
            frames_dir="",
            raw_output_json="",
            schema_valid=True,
            frame_count=1,
            errors=[],
        )

    monkeypatch.setattr(pipeline_module, "_cuda_device_count", lambda: 2)
    monkeypatch.setattr(pipeline_module, "run_camera_pipeline", fake_cam)

    run_pipeline(cfg, executor_factory=ThreadPoolExecutor)
    assert seen_devices == {"camera_a": "cuda:0", "camera_b": "cuda:1"}


def test_phase2_run_steps_uses_per_gpu_locks_when_two_gpus_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    barrier = threading.Barrier(2, timeout=5)
    seen_devices: dict[str, str] = {}

    def fake_run(step: CommandStep, cwd: Path, log_path: Path) -> None:
        dev = step.argv[step.argv.index("--device") + 1]
        seen_devices[str(step.camera_id)] = dev
        barrier.wait()  # proves both GPUs run concurrently!

    monkeypatch.setattr(portal_jobs, "_cuda_device_count", lambda: 2)
    monkeypatch.setattr(portal_jobs, "run_command_step", fake_run)

    steps = [
        CommandStep(
            "refine keypoints camera_a",
            ["py", "-m", "video_inference.topdown_refine", "--device", "cuda"],
            "camera_a",
            gpu_heavy=True,
        ),
        CommandStep(
            "refine keypoints camera_b",
            ["py", "-m", "video_inference.topdown_refine", "--device", "cuda"],
            "camera_b",
            gpu_heavy=True,
        ),
    ]
    run_steps(steps, tmp_path, tmp_path / "job.log", parallel_cameras=True)
    assert seen_devices == {"camera_a": "cuda:0", "camera_b": "cuda:1"}


def test_make_result_zip_uses_stored_for_media_and_deflated_for_csv(
    tmp_path: Path,
) -> None:
    session_dir = tmp_path / "out" / "S1"
    cam_dir = session_dir / "camera_a"
    cam_dir.mkdir(parents=True)
    (cam_dir / "tracks_2d_smooth.csv").write_text("a,b\n1,2\n" * 50, encoding="utf-8")
    (cam_dir / "overlay_block.mp4").write_bytes(b"\x00\x01\x02" * 50)
    (cam_dir / "plot.png").write_bytes(b"\x89PNG" * 50)
    (cam_dir / "gaze_heatmaps.npz").write_bytes(b"PK" * 50)

    zip_path = tmp_path / "S1_results.zip"
    make_result_zip(session_dir, zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        by_name = {info.filename: info.compress_type for info in zf.infolist()}
    assert by_name["S1/camera_a/tracks_2d_smooth.csv"] == zipfile.ZIP_DEFLATED
    assert by_name["S1/camera_a/overlay_block.mp4"] == zipfile.ZIP_STORED
    assert by_name["S1/camera_a/plot.png"] == zipfile.ZIP_STORED
    assert by_name["S1/camera_a/gaze_heatmaps.npz"] == zipfile.ZIP_STORED


def test_heatmap_float16_roundtrip_parity() -> None:
    from gaze_analysis.gaze_categories import heatmap_overlap

    rng = np.random.default_rng(42)
    a = rng.random((64, 64), dtype=np.float32)
    b = rng.random((64, 64), dtype=np.float32)
    ref = heatmap_overlap(a, b)
    f16_as_f32 = heatmap_overlap(
        a.astype(np.float16).astype(np.float32),
        b.astype(np.float16).astype(np.float32),
    )
    assert f16_as_f32 == pytest.approx(ref, abs=1e-3)


def test_vectorized_assignment_to_tables_matches_reference_exactly() -> None:
    from video_inference.offline_assoc import (
        POSE_COLUMNS,
        ROLE_TRACK_ID,
        TRACK_COLUMNS,
        FrameDetections,
        assignment_to_tables,
    )

    rng = np.random.default_rng(7)
    frames = [
        FrameDetections(
            frame_idx=fidx,
            timestamp_s=fidx * 0.2,
            boxes=rng.uniform(0, 500, size=(3, 4)).astype(np.float32),
            conf=rng.uniform(0.5, 0.99, size=(3,)).astype(np.float32),
            keypoints=rng.uniform(0, 500, size=(3, 17, 3)).astype(np.float32),
            embeddings=rng.normal(size=(3, 4)).astype(np.float32),
        )
        for fidx in (10, 5, 20)
    ]
    assign = pd.DataFrame(
        [
            {
                "frame_idx": 20,
                "timestamp_s": 4.0,
                "role": "child",
                "x1": 1.0,
                "y1": 2.0,
                "x2": 3.0,
                "y2": 4.0,
                "conf": 0.8,
                "det_index": 2,
                "filled": False,
            },
            {
                "frame_idx": 5,
                "timestamp_s": 1.0,
                "role": "parent",
                "x1": 5.0,
                "y1": 6.0,
                "x2": 7.0,
                "y2": 8.0,
                "conf": 0.95,
                "det_index": 0,
                "filled": False,
            },
            {
                "frame_idx": 20,
                "timestamp_s": 4.0,
                "role": "parent",
                "x1": 9.0,
                "y1": 10.0,
                "x2": 11.0,
                "y2": 12.0,
                "conf": 0.9,
                "det_index": 1,
                "filled": False,
            },
        ]
    )

    tracks, pose = assignment_to_tables(assign, frames)

    # Reference implementation (original loop).
    by_frame = {f.frame_idx: f for f in frames}
    tr_rows, po_rows = [], []
    for r in assign.itertuples(index=False):
        tid = ROLE_TRACK_ID[r.role]
        tr_rows.append(
            [r.frame_idx, r.timestamp_s, tid, r.role, r.x1, r.y1, r.x2, r.y2, r.conf]
        )
        for k, (x, y, c) in enumerate(
            by_frame[r.frame_idx].keypoints[int(r.det_index)]
        ):
            po_rows.append(
                [r.frame_idx, r.timestamp_s, tid, r.role, f"kp_{k:03d}", x, y, 0.0, c]
            )
    ref_tracks = (
        pd.DataFrame(tr_rows, columns=TRACK_COLUMNS)
        .sort_values(["frame_idx", "track_id"])
        .reset_index(drop=True)
    )
    ref_pose = (
        pd.DataFrame(po_rows, columns=POSE_COLUMNS)
        .sort_values(["frame_idx", "track_id", "keypoint_name"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(tracks, ref_tracks)
    pd.testing.assert_frame_equal(pose, ref_pose)

    # Empty input produces empty schema-valid DataFrames.
    empty_t, empty_p = assignment_to_tables(assign.iloc[0:0], frames)
    assert list(empty_t.columns) == TRACK_COLUMNS and empty_t.empty
    assert list(empty_p.columns) == POSE_COLUMNS and empty_p.empty


def test_split_at_identity_changes_skips_change_scores_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from video_inference import offline_assoc

    def boom(*_a, **_kw):
        raise AssertionError("_change_scores should not be called when disabled")

    monkeypatch.setattr(offline_assoc, "_change_scores", boom)
    tr = offline_assoc.Tracklet(frames=[0, 1], dets=[0, 0])
    out = offline_assoc._split_at_identity_changes(
        [tr], offline_assoc.AssocConfig(change_threshold=None)
    )
    assert out == [tr]


# ---------------------------------------------------------------------------
# 4. Scripts fixes
# ---------------------------------------------------------------------------


def _load_script(name: str):
    import sys

    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"_pr_b_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_compress_script_no_overwrite_keeps_existing_file_and_reports_missing_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script("compress_videos_for_portal.py")
    inp = tmp_path / "raw.mov"
    out = tmp_path / "raw_portal.mp4"
    inp.write_bytes(b"raw")
    out.write_bytes(b"precious-existing")

    result = mod.compress_one_video(
        input_path=inp,
        output_path=out,
        settings=mod.CompressionSettings(overwrite=False),
        encoders=("h264_nvenc", "libx264"),
    )
    assert result["skipped"] is True
    assert out.read_bytes() == b"precious-existing"

    # Missing ffmpeg gives clear message instead of raw FileNotFoundError.
    out2 = tmp_path / "other_portal.mp4"
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError())
    )
    with pytest.raises(RuntimeError, match="Install ffmpeg"):
        mod.compress_one_video(
            input_path=inp,
            output_path=out2,
            settings=mod.CompressionSettings(ffmpeg_bin="missing_ffmpeg"),
            encoders=("libx264",),
        )


def test_migrate_script_does_not_move_conflicted_portal_uploads_into_videos(
    tmp_path: Path,
) -> None:
    mod = _load_script("migrate_data_layout.py")
    for rel, text in (
        ("video_inference/data/portal_uploads/job1/a.mp4", "old"),
        ("data/uploads/job1/a.mp4", "new"),
        ("video_inference/data/raw.mov", "vid"),
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    report = mod.migrate(tmp_path)
    assert (tmp_path / "data/videos/raw.mov").exists()
    assert not (tmp_path / "data/videos/portal_uploads").exists()
    assert (tmp_path / "video_inference/data/portal_uploads/job1/a.mp4").exists()
    assert any("a.mp4" in c for c in report["conflicts"])


def test_auth_csrf_endpoint_recovers_after_relogin(portal_env: Path) -> None:
    with TestClient(portal_app.app, base_url="https://testserver") as test_client:
        # Unauthenticated request returns 401 (never 303 redirect).
        unauth = test_client.get("/auth/csrf", follow_redirects=False)
        assert unauth.status_code == 401

        login = test_client.post(
            "/login", data={"password": "test-password"}, follow_redirects=False
        )
        assert login.status_code == 303
        token = test_client.cookies.get("portal_session")
        assert token is not None

        resp = test_client.get("/auth/csrf")
        assert resp.status_code == 200
        assert resp.json()["csrf_token"] == portal_app.csrf_token_for_session(token)


def test_cli_parsers_accept_indexed_cuda_device() -> None:
    from video_inference.pipeline import build_arg_parser as pipeline_parser
    from video_inference.ultralytics_runner import build_arg_parser as ultra_parser

    p_args = pipeline_parser().parse_args(
        ["run", "--session-id", "S1", "--video-a", "a.mp4", "--device", "cuda:1"]
    )
    assert p_args.device == "cuda:1"

    u_args = ultra_parser().parse_args(
        [
            "--model-path",
            "yolo.pt",
            "--image-folder",
            "f",
            "--output-json",
            "o.json",
            "--device",
            "cuda:1",
        ]
    )
    assert u_args.device == "cuda:1"

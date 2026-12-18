"""Portal lifecycle tests: auto-update, restart-when-idle, metrics refresh, and run logs."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

import portal.app as pa
import portal.jobs as pj
from portal import refresh, restart, run_log, update
from portal.code_version import CodeVersion, read_code_version, update_waiting
from tests.factories import make_job_config, make_portal_job
from video_analysis.pose_metrics import METRICS_VERSION

V_A = CodeVersion("master", "aaa1111")
V_B = CodeVersion("master", "bbb2222")
V_FEAT = CodeVersion("feat/x", "ccc3333")


def _cp(out="", err="", rc=0):
    return subprocess.CompletedProcess(["git"], rc, stdout=out, stderr=err)


@pytest.fixture
def env(portal_env, monkeypatch):
    pa.JOB_ROOT.mkdir(parents=True, exist_ok=True)
    pa.UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("PORTAL_AUTO_RESTART", raising=False)
    monkeypatch.setattr(run_log, "_git_commit", lambda: "abc123")
    monkeypatch.setattr(run_log, "_gpu_names", lambda: ["NVIDIA RTX A6000"])
    return portal_env


def _job_up(root, jid, state):
    jdir = make_portal_job(root, jid, state=state, message="x", with_config=False)
    up = root / "portal_uploads" / jid
    up.mkdir(parents=True, exist_ok=True)
    (up / "camera_a.mp4").write_bytes(b"video")
    return jdir


def _rjob(
    jroot,
    out,
    jid="20261121_180741_1018v4_abc",
    sid="1018v4",
    state="complete",
    gaze=True,
):
    jdir = jroot / jid
    jdir.mkdir(parents=True, exist_ok=True)
    pj.write_status(jdir, {"state": state, "message": "Done."})
    cfg = {
        "session_id": sid,
        "job_dir": "C:/old/layout/j",
        "session_config_path": "C:/old/layout/s.json",
    }
    (jdir / "job_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (jdir / "session_config.json").write_text("{}", encoding="utf-8")
    (jdir / "job.log").write_text("", encoding="utf-8")
    for cam in ("camera_a", "camera_b"):
        cdir = out / sid / cam
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "pose_3d_smooth.csv").write_text("x", encoding="utf-8")
        if gaze:
            (cdir / "synchrony_metrics.csv").write_text("x", encoding="utf-8")
    return jdir


def _git(cwd, *args):
    cmd = [
        "git",
        "-c",
        "user.name=T",
        "-c",
        "user.email=t@e",
        "-c",
        "init.defaultBranch=master",
        *args,
    ]
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def _init_repo(repo):
    repo.mkdir(parents=True, exist_ok=True)
    if _git(repo, "init", "-q").returncode != 0:
        pytest.skip("git init unavailable")
    (repo / "app.py").write_text("v1\n", encoding="utf-8")
    if (
        _git(repo, "add", "app.py").returncode != 0
        or _git(repo, "commit", "-q", "-m", "v1").returncode != 0
    ):
        pytest.skip("git commit unavailable")


def test_read_code_version_real_and_outside_git(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _init_repo(repo)
    ver = read_code_version(repo)
    assert ver is not None and ver.branch == "master" and len(ver.commit) == 40
    monkeypatch.setattr(update, "_git", lambda _r, *a, timeout=10.0: _cp(rc=128))
    assert read_code_version(tmp_path) is None


@pytest.mark.parametrize(
    ("s", "c", "exp"),
    [
        (V_A, V_B, True),
        (V_A, V_A, False),
        (V_A, V_FEAT, False),
        (V_FEAT, CodeVersion("feat/x", "ddd"), False),
        (V_FEAT, V_B, True),
        (None, V_B, False),
        (V_A, None, False),
    ],
)
def test_update_waiting(s, c, exp):
    assert update_waiting(s, c) is exp


@pytest.mark.parametrize(
    ("cur", "ev", "exp"),
    [(V_B, None, True), (V_A, None, False), (V_FEAT, None, False), (V_B, "0", False)],
)
def test_watcher_checks_code_update(tmp_path, env, monkeypatch, cur, ev, exp):
    monkeypatch.setattr(pa, "read_code_version", lambda _r: cur)
    if ev is not None:
        monkeypatch.setenv("PORTAL_AUTO_RESTART", ev)
    assert pa.check_for_code_update(V_A, tmp_path) is exp
    assert pa.restart_flag_path().exists() is exp


def test_watcher_pending_request_and_clear(tmp_path, env, monkeypatch):
    flag = pa.request_restart()
    flag.write_text("earlier request", encoding="utf-8")
    monkeypatch.setattr(pa, "read_code_version", lambda _r: V_B)
    assert not pa.check_for_code_update(V_A, tmp_path)
    assert flag.read_text("utf-8") == "earlier request"
    pa.clear_restart_request()
    assert not pa.restart_flag_path().exists()


def test_update_portal_updated_current_and_refusals(tmp_path, env, monkeypatch):
    st = {"c": "aaa1111", "to": "bbb2222"}

    def fake_git(_r, *a, timeout=120.0):
        if a == ("rev-parse", "--abbrev-ref", "HEAD"):
            return _cp("master\n")
        if a == ("rev-parse", "HEAD"):
            return _cp(st["c"] + "\n")
        if a == ("pull", "--ff-only"):
            st["c"] = st["to"]
            return _cp("Updating\n")
        if a[:2] == ("log", "--oneline"):
            return _cp("bbb2222 change app.py\n")
        raise AssertionError(a)

    mp = monkeypatch
    mp.setattr(update, "_git", fake_git)
    upd = update.update_portal(tmp_path)
    assert upd.status == "updated" and any("change app.py" in c for c in upd.commits)
    assert pa.restart_flag_path().exists()

    pa.clear_restart_request()
    st["to"] = st["c"]
    assert update.update_portal(tmp_path).status == "up_to_date"
    assert not pa.restart_flag_path().exists()

    mp.setattr(update, "read_code_version", lambda _r: V_FEAT)
    br = update.update_portal(tmp_path)
    assert br.status == "refused" and "feat/x" in br.message and "master" in br.message
    assert not pa.restart_flag_path().exists()

    mp.setattr(update, "read_code_version", lambda _r: V_A)
    ff_err = _cp(err="fatal: Not possible to fast-forward\n", rc=128)
    mp.setattr(update, "_git", lambda _r, *a, timeout=120.0: ff_err)
    div = update.update_portal(tmp_path)
    assert div.status == "refused" and "fast-forward" in div.message
    assert not pa.restart_flag_path().exists()


def test_update_main_and_restart_loop(tmp_path, env, monkeypatch, capsys):
    mp = monkeypatch
    vers = iter([V_A, V_B])
    mp.setattr(update, "read_code_version", lambda _r: next(vers))
    mp.setattr(update, "_git", lambda _r, *a, timeout=120.0: _cp("bbb2222 change\n"))
    assert update.main(["--repo", str(tmp_path)]) == 0
    assert "restart" in capsys.readouterr().out.lower()
    mp.setattr(update, "read_code_version", lambda _r: V_FEAT)
    assert update.main(["--repo", str(tmp_path)]) == 1

    mp.setattr(pa, "read_code_version", lambda _r: V_B)
    mp.setattr(pa, "REPO_ROOT", tmp_path)
    mp.setattr(pa, "RESTART_POLL_S", 0.01)
    mp.setattr(pa, "CODE_CHECK_S", 0.0)
    mp.setattr(pa, "portal_is_idle", lambda: True)
    exits: list[int] = []

    def fake_exit(code):
        exits.append(code)
        raise SystemExit(code)

    mp.setattr(pa.os, "_exit", fake_exit)
    with pytest.raises(SystemExit):
        asyncio.run(asyncio.wait_for(pa._restart_when_idle_loop(V_A), timeout=10))
    assert exits == [pa.RESTART_EXIT_CODE]


def test_real_git_clone_update_integration(tmp_path, env):
    origin, clone = tmp_path / "origin", tmp_path / "portal"
    _init_repo(origin)
    if _git(tmp_path, "clone", "-q", str(origin), str(clone)).returncode != 0:
        pytest.skip("local git clone blocked by sandbox/environment")
    v1 = read_code_version(clone)
    assert v1 is not None and v1.branch == "master"
    (origin / "app.py").write_text("v2", encoding="utf-8")
    _git(origin, "add", "app.py")
    _git(origin, "commit", "-q", "-m", "v2")
    assert update.update_portal(clone).status == "updated"
    assert pa.restart_flag_path().exists()


def test_startup_cleanup_and_missing_root(tmp_path, env, monkeypatch):
    states = (
        "complete",
        "failed",
        "awaiting_annotation",
        "running",
        "queued",
        "uploading",
    )
    jobs = {s: _job_up(env, f"j_{s}", s) for s in states}
    (pa.UPLOAD_ROOT / "orphan").mkdir()
    log = pa.JOB_ROOT / "server.out.log"
    log.write_text("log", encoding="utf-8")

    assert pa.tidy_jobs_on_startup() == {
        "kept": 6,
        "interrupted": 3,
        "uploads_removed": 6,
    }
    assert all(p.exists() for p in jobs.values()) and log.exists()
    for s in ("running", "queued", "uploading"):
        st = pj.read_status(jobs[s])
        assert st["state"] == "failed" and "restarted" in st["message"]
    assert pj.read_status(jobs["complete"])["state"] == "complete"
    assert pj.read_status(jobs["awaiting_annotation"])["state"] == "awaiting_annotation"
    assert (pa.UPLOAD_ROOT / "j_awaiting_annotation").exists()
    for nm in (
        "j_complete",
        "j_failed",
        "j_running",
        "j_queued",
        "j_uploading",
        "orphan",
    ):
        assert not (pa.UPLOAD_ROOT / nm).exists()

    monkeypatch.setattr(pa, "JOB_ROOT", tmp_path / "missing")
    monkeypatch.setattr(pa, "UPLOAD_ROOT", tmp_path / "uploads")
    assert pa.tidy_jobs_on_startup() == {
        "kept": 0,
        "interrupted": 0,
        "uploads_removed": 0,
    }


@pytest.mark.parametrize(
    ("state", "idle"),
    [
        ("running", False),
        ("queued", False),
        ("uploading", False),
        ("awaiting_annotation", True),
        ("complete", True),
        ("failed", True),
    ],
)
def test_portal_is_idle(env, state, idle):
    _job_up(env, "j", state)
    assert pa.portal_is_idle() is idle


def test_idle_edge_cases_restart_cli_and_startup_refresh(env, monkeypatch, capsys):
    jdir = _job_up(env, "j", "uploading")
    old = time.time() - 2 * pa.STALE_UPLOAD_S
    os.utime(jdir / "status.json", (old, old))
    assert pa.portal_is_idle() is True

    refresh._refreshing.set()
    try:
        assert pa.portal_is_idle() is False
    finally:
        refresh._refreshing.clear()
    assert pa.portal_is_idle() is True

    pj.write_status(jdir, {"state": "running", "message": "x"})
    pa.request_restart()
    assert pa.restart_due() is False and pa.restart_flag_path().exists()
    pj.write_status(jdir, {"state": "complete", "message": "done"})
    assert pa.restart_due() is True and not pa.restart_flag_path().exists()

    restart.main([])
    assert pa.restart_flag_path().exists()
    assert "restart" in capsys.readouterr().out.lower()
    restart.main(["--cancel"])
    assert not pa.restart_flag_path().exists()

    calls: list[tuple] = []

    def _stub_refresh(*a, **k):
        calls.append((a, k))
        return {"refreshed": 0, "failed": 0}

    monkeypatch.setattr(refresh, "refresh_outdated_jobs", _stub_refresh)
    t = pa.start_metrics_refresh()
    t.join(timeout=5)
    assert calls and calls[0][0][0] == pa.JOB_ROOT
    assert calls[0][1]["lock"] is pa.JOB_RUN_LOCK


def test_refresh_eligibility_and_steps(tmp_path):
    jobs, out = tmp_path / "jobs", tmp_path / "out"
    job = _rjob(jobs, out)
    assert refresh.needs_refresh(job, out)
    refresh.write_marker(job)
    assert (job / refresh.MARKER_NAME).read_text("utf-8").strip() == METRICS_VERSION
    assert not refresh.needs_refresh(job, out)

    running = _rjob(jobs, out, jid="j_run", state="running")
    orphan = _rjob(jobs, out, jid="j_gone", sid="gone")
    for cam in ("camera_a", "camera_b"):
        (out / "gone" / cam / "pose_3d_smooth.csv").unlink()
    assert not refresh.needs_refresh(running, out)
    assert not refresh.needs_refresh(orphan, out)

    steps = refresh.refresh_steps(job, out, python="py")
    assert [s.name for s in steps] == [
        "pose metrics camera_a",
        "gaze dashboard camera_a",
        "pose metrics camera_b",
        "gaze dashboard camera_b",
        "session report",
    ]
    joined = " ".join(" ".join(s.argv) for s in steps)
    assert "C:/old/layout" not in joined
    assert str(job / "session_config.json") in joined and str(out / "1018v4") in joined
    assert not any("infer" in a or "visualize" in a for s in steps for a in s.argv)

    j_ng = _rjob(jobs, out, jid="j_ng", sid="1019v4", gaze=False)
    names_ng = [s.name for s in refresh.refresh_steps(j_ng, out, "py")]
    assert "gaze dashboard camera_a" not in names_ng
    (out / "1019v4" / "camera_a" / "gaze_heatmap.csv").write_text("x", encoding="utf-8")
    hm = set(s.name for s in refresh.refresh_steps(j_ng, out, "py"))
    assert {
        "gaze synchrony camera_a",
        "gaze metrics camera_a",
        "gaze dashboard camera_a",
    } <= hm
    assert "gaze synchrony camera_b" not in hm


def test_refresh_execution_busy_failure_and_newest_only(tmp_path, monkeypatch):
    jobs, out = tmp_path / "jobs", tmp_path / "out"
    job = _rjob(jobs, out)
    ran, busy = [], []

    def rec(step, cwd, log_path):
        ran.append(step.name)
        busy.append(refresh.is_refreshing())

    monkeypatch.setattr(refresh, "run_command_step", rec)
    res = refresh.refresh_outdated_jobs(jobs, out, repo_root=tmp_path)
    assert res == {"refreshed": 1, "failed": 0}
    assert ran[-1] == "session report" and busy and all(busy)
    assert not refresh.is_refreshing() and not refresh.needs_refresh(job, out)
    st = pj.read_status(job)
    assert st["state"] == "complete" and st["message"] == "Done."
    assert Path(st["result_zip"]) == job / "1018v4_results.zip"
    assert Path(st["result_zip"]).exists()
    assert any("recalculated" in n for n in pj.read_job_notes(job))

    j2, o2 = tmp_path / "j2", tmp_path / "o2"
    old_j = _rjob(j2, o2, jid="20261101_000000_1018v4_old")
    boom = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))  # noqa: E731
    monkeypatch.setattr(refresh, "run_command_step", boom)
    assert refresh.refresh_outdated_jobs(j2, o2, repo_root=tmp_path) == {
        "refreshed": 0,
        "failed": 1,
    }
    assert (
        refresh.needs_refresh(old_j, o2)
        and pj.read_status(old_j)["state"] == "complete"
    )

    new_j = _rjob(j2, o2, jid="20261121_000000_1018v4_new")
    refresh.write_marker(new_j)
    ran2: list[str] = []
    monkeypatch.setattr(
        refresh, "run_command_step", lambda step, cwd, log_path: ran2.append(step.name)
    )
    assert refresh.refresh_outdated_jobs(j2, o2, repo_root=tmp_path) == {
        "refreshed": 0,
        "failed": 0,
    }
    assert ran2 == [] and not (old_j / refresh.MARKER_NAME).exists()


def test_run_log_git_and_gpu_probes(monkeypatch):
    monkeypatch.setattr(run_log, "git_run", lambda _r, *a, timeout=5.0: "deadbee")
    assert run_log._git_commit() == "deadbee"
    monkeypatch.setattr(
        run_log.subprocess, "run", lambda *a, **k: _cp("RTX A6000\n\nRTX 4090\n")
    )
    assert run_log._gpu_names() == ["RTX A6000", "RTX 4090"]
    err = lambda *a, **k: (_ for _ in ()).throw(OSError("no smi"))  # noqa: E731
    monkeypatch.setattr(run_log.subprocess, "run", err)
    assert run_log._gpu_names() == []


@pytest.mark.parametrize(
    ("name", "code", "cam", "ok"),
    [
        ("pose metrics camera_a", "print('hi')", "camera_a", True),
        ("boom", "raise SystemExit(3)", None, False),
    ],
)
def test_run_command_step_records_timing(tmp_path, name, code, cam, ok):
    step = pj.CommandStep(name=name, argv=[sys.executable, "-c", code], camera_id=cam)
    if ok:
        pj.run_command_step(step, cwd=tmp_path, log_path=tmp_path / "job.log")
    else:
        with pytest.raises(subprocess.CalledProcessError):
            pj.run_command_step(step, cwd=tmp_path, log_path=tmp_path / "job.log")
    rec = json.loads(
        (tmp_path / run_log.STEP_TIMINGS).read_text("utf-8").splitlines()[-1]
    )
    assert rec["step"] == name and rec["camera"] == cam
    assert rec["ok"] is ok and rec["seconds"] >= 0


def test_write_run_record_complete_failed_and_never_raises(tmp_path, env, monkeypatch):
    blk = [pj.SessionBlock("grocery", 0.0, 600.0, "gray")]
    cfg = make_job_config(
        tmp_path, job_id="job-1", session_id="1021", two_cameras=False, blocks=blk
    )
    cfg.job_dir.mkdir(parents=True, exist_ok=True)
    vinfo = {
        "original_filename": "1021_A.mp4",
        "size_bytes": 30_000_000,
        "duration_s": 2500.0,
    }
    meta = {
        "created_at": "2026-11-17T10:00:00",
        "upload_finished_at": "2026-11-17T10:05:00",
        "videos": {"camera_a": vinfo},
    }
    (cfg.job_dir / "submission_metadata.json").write_text(
        json.dumps(meta), encoding="utf-8"
    )
    fdir = cfg.session_output_dir / "camera_a" / "frames"
    fdir.mkdir(parents=True)
    (fdir / "extraction_info.json").write_text(
        '{"source_fps":10.0,"achieved_frame_rate":5.0}', encoding="utf-8"
    )
    (fdir / "frame_index.csv").write_text(
        "frame_idx,timestamp_s,image_name\n0,0.0,a.jpg\n1,0.2,b.jpg\n", encoding="utf-8"
    )
    row = {
        "camera_id": "camera_a",
        "task": "grocery",
        "valid_seconds_both": 400.0,
        "quality_verdict": "usable",
    }
    pd.DataFrame([row]).to_csv(cfg.session_output_dir / "task_metrics.csv", index=False)
    t0 = 1_800_000_000.0
    for nm, cam, s, e in (
        ("pose inference", None, t0, t0 + 120),
        ("filter tracks camera_a", "camera_a", t0 + 720, t0 + 760),
        ("session report", None, t0 + 800, t0 + 810),
    ):
        run_log.record_step(cfg.job_dir, nm, cam, s, e, True)

    rec = run_log.write_run_record(cfg, "complete")
    assert rec["state"] == "complete" and rec["code"]["git_commit"] == "abc123"
    assert rec["machine"]["gpus"] == ["NVIDIA RTX A6000"]
    va = rec["videos"]["camera_a"]
    assert va["size_mb"] == pytest.approx(30.0) and va["frames_extracted"] == 2
    assert va["achieved_frame_rate"] == 5.0
    d = rec["durations_s"]
    got_d = [d[k] for k in ("upload", "label_wait", "phase2", "processing")]
    assert got_d == pytest.approx([300.0, 600.0, 90.0, 210.0])
    assert rec["results"] == [row]
    assert json.loads((cfg.job_dir / "run_info.json").read_text())["job_id"] == "job-1"
    assert (cfg.session_output_dir / "run_info.json").exists()
    last = (cfg.output_root / run_log.RUNS_JSONL).read_text().splitlines()[-1]
    assert json.loads(last)["session_id"] == "1021"

    lines = "\n".join(f"line {i}" for i in range(100))
    (cfg.job_dir / "job.log").write_text(lines, encoding="utf-8")
    err = RuntimeError("ffmpeg exploded")
    err.portal_step_name = "pose inference"  # type: ignore[attr-defined]
    fail = run_log.write_run_record(cfg, "failed", error=err)
    assert fail["state"] == "failed" and fail["failed_step"] == "pose inference"
    assert "ffmpeg exploded" in fail["error"]
    assert fail["log_tail"][-1] == "line 99" and len(fail["log_tail"]) == 30

    disk_err = lambda *a, **k: (_ for _ in ()).throw(OSError("disk"))  # noqa: E731
    monkeypatch.setattr(run_log, "_build_record", disk_err)
    assert run_log.write_run_record(cfg, "complete") == {}
